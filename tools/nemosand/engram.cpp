
#include "llama.h"
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <string>
#include <vector>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <algorithm>
struct nc_engram_state {
 std::vector<uint64_t> mult={76632096046245,4839876093313,35959672319349,73987337458391,67716810739261,51510806800915,30921347202721,82619226485591};
 std::vector<uint32_t> head_primes={16000057,16000079,16000081,16000097,16000121,16000129,16000133,16000183,16000189,16000207,16000211,16000253,16000277,16000289,16000307,16000321,16000339,16000381,16000393,16000399,16000403,16000409,16000447,16000463,16000477,16000487,16000499,16000507,16000511,16000573,16000609,16000627,16000667,16000669,16000693,16000697,16000711,16000729,16000759,16000769,16000781,16000799,16000813,16000819,16000841,16000877,16000879,16000889},head_offsets={0,16000057,32000136,48000217,64000314,80000435,96000564,112000697,128000880,144001069,160001276,176001487,192001740,208002017,224002306,240002613,256002934,272003273,288003654,304004047,320004446,336004849,352005258,368005705,384006168,400006645,416007132,432007631,448008138,464008649,480009222,496009831,512010458,528011125,544011794,560012487,576013184,592013895,608014624,624015383,640016152,656016933,672017732,688018545,704019364,720020205,736021082,752021961};
 std::vector<int64_t> token_map;
 int64_t pad_mapped=2;
 int mode=0;
 uint64_t shuffle_seed=0;
};
static constexpr int64_t  NC_ENG_N_SLOTS      = 2;    // slot 0 (blk.1), slot 1 (blk.14)
static constexpr int64_t  NC_ENG_N_EMBD       = 3072;
static constexpr int64_t  NC_ENG_N_STREAM     = 3;
static constexpr int64_t  NC_ENG_N_GRAM       = 4;
static constexpr int64_t  NC_ENG_HEADS_PER    = 8;
static constexpr int64_t  NC_ENG_N_COLS       = (NC_ENG_N_GRAM - 1) * NC_ENG_HEADS_PER; // 24
static constexpr int64_t  NC_ENG_HEAD_DIM     = 256;
static constexpr int64_t  NC_ENG_ROW_DIM      = NC_ENG_N_COLS * NC_ENG_HEAD_DIM;        // 6144
static constexpr int64_t  NC_ENG_KV_ROWS      = NC_ENG_N_EMBD * (NC_ENG_N_STREAM + 1);  // 12288
static constexpr int64_t  NC_ENG_Q8_BLK_SZ    = 32;
static constexpr int64_t  NC_ENG_Q8_BLK_BYTE  = 34;                                     // fp16 + 32*int8
static constexpr int64_t  NC_ENG_ROW_BYTES    = (NC_ENG_HEAD_DIM / NC_ENG_Q8_BLK_SZ) * NC_ENG_Q8_BLK_BYTE; // 272
static constexpr int64_t  NC_ENG_PAD_ID       = 2;
static constexpr int64_t  NC_ENG_DEAD         = -1;
static constexpr int64_t  NC_ENG_MAX_POS      = 2097152;                                // 2M pos safety cap

static constexpr uint32_t NC_ENG_CACHE_BITS   = 17;
static constexpr uint32_t NC_ENG_CACHE_SLOTS  = (1u << NC_ENG_CACHE_BITS);              // 131072 rows = 128 MiB FP32
static bool nc_complete_utf8_end(const std::string & text) {
    const size_t n = text.size();
    if (n == 0) return false;
    size_t i = n - 1;
    while (i > 0 && n - i < 4 && ((uint8_t) text[i] & 0xc0) == 0x80) --i;
    const uint8_t b = (uint8_t) text[i];
    if (b < 0x80) return n - i == 1;
    if (b < 0xc2 || b > 0xf4) return false;
    const size_t width = (b < 0xe0 ? 2u : b < 0xf0 ? 3u : 4u);
    if (n - i != width) return false;
    if (width >= 3u) {
        const uint8_t b1 = (uint8_t) text[i + 1];
        if ((b == 0xe0 && b1 < 0xa0) || (b == 0xed && b1 >= 0xa0)) return false;
        if ((b == 0xf0 && b1 < 0x90) || (b == 0xf4 && b1 > 0x8f)) return false;
    }
    return true;
}

static void nc_strip_leading_utf8_cont(std::string & text) {
    size_t k = 0;
    while (k < text.size() && ((uint8_t) text[k] & 0xc0) == 0x80) ++k;
    if (k > 0) text.erase(0, k);
}

static inline bool nc_is_nano_control(const llama_vocab * vocab, llama_token t) {
    if (t < 0 || t < 1000) return true;
    return llama_vocab_is_control(vocab, t);
}

static inline void nc_append_piece(const llama_vocab * vocab, llama_token tk, char * piece_buf, size_t buf_cap, std::string & dst) {
    int32_t pn = llama_token_to_piece(vocab, tk, piece_buf, (int32_t) buf_cap, 0, false);
    if (pn > 0) {
        dst.append(piece_buf, (size_t) pn);
    } else if (pn < 0) {
        std::string big((size_t) (-pn), '\0');
        int32_t pn2 = llama_token_to_piece(vocab, tk, big.data(), -pn, 0, false);
        if (pn2 > 0) dst.append(big.data(), (size_t) pn2);
    }
}
static inline void nc_dequant_q8_0_row(const uint8_t * raw, float * dst) {
    for (int b = 0; b < 8; ++b) {
        const uint8_t * bp = raw + b * NC_ENG_Q8_BLK_BYTE;
        uint16_t h;
        std::memcpy(&h, bp, sizeof(uint16_t));
        const float d = ggml_fp16_to_fp32(h);
        const int8_t * qs = reinterpret_cast<const int8_t *>(bp + 2);
        float * out = dst + b * 32;
        for (int j = 0; j < 32; ++j) {
            out[j] = d * (float) qs[j];
        }
    }
}

static inline int32_t nc_shuffle_in_bucket(int32_t row_id, uint32_t offset, uint32_t prime, uint64_t seed, int slot, int col) {
    uint64_t r = (uint64_t) ((uint32_t) row_id - offset);
    uint64_t x = r + 0x9e3779b97f4a7c15ULL * (seed * 64ULL + (uint64_t) slot * 24ULL + (uint64_t) col + 1ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return (int32_t) (offset + (uint32_t) (x % (uint64_t) prime));
}

static inline bool nc_hash_from_ds_ids(
        const nc_engram_state & st,
        int slot,
        const llama_token * ds_ids,
        int n_ds,
        int32_t * out_rows) {
    const uint64_t * mult   = st.mult.data()         + (size_t) slot * NC_ENG_N_GRAM;
    const uint32_t * primes = st.head_primes.data()  + (size_t) slot * NC_ENG_N_COLS;
    const uint32_t * offs   = st.head_offsets.data() + (size_t) slot * NC_ENG_N_COLS;
    const int64_t pad = st.pad_mapped;

    auto cid = [&](llama_token t) -> int64_t {
        if (t < 0 || (size_t) t >= st.token_map.size()) return NC_ENG_DEAD;
        return st.token_map[(size_t) t];
    };

    if (n_ds <= 0) return false;
    int64_t c0 = cid(ds_ids[n_ds - 1]);
    if (c0 == NC_ENG_DEAD) return false; // unmapped current token -> dead (do not inject phantom PAD-4gram!)

    uint64_t toks[NC_ENG_N_GRAM];
    toks[0] = (uint64_t) c0;
    bool blocked = false;
    for (int64_t s = 1; s < NC_ENG_N_GRAM; ++s) {
        int idx = n_ds - 1 - (int) s;
        int64_t c = (idx < 0) ? NC_ENG_DEAD : cid(ds_ids[idx]);
        blocked = blocked || (c == NC_ENG_DEAD);
        toks[s] = blocked ? (uint64_t) pad : (uint64_t) c;
    }

    uint64_t rolling = toks[0] * mult[0];
    for (int64_t o = 1; o < NC_ENG_N_GRAM; ++o) {
        rolling ^= toks[o] * mult[o];
        for (int64_t h = 0; h < NC_ENG_HEADS_PER; ++h) {
            const int64_t col = (o - 1) * NC_ENG_HEADS_PER + h;
            int32_t rid = (int32_t) (rolling % primes[col] + offs[col]);
            if (st.mode == 1) {
                rid = nc_shuffle_in_bucket(rid, offs[col], primes[col], st.shuffle_seed, slot, (int) col);
            }
            out_rows[col] = rid;
        }
    }
    return true;
}
static const char* path(const char* k){auto p=getenv(k); if(!p)throw std::runtime_error(k);return p;}
static const llama_vocab* vocab(const char*k){
 auto p=llama_model_default_params();p.vocab_only=true;p.load_mode=LLAMA_LOAD_MODE_NONE;
 FILE*f=fopen(path(k),"rb");if(!f)throw std::runtime_error(k);
 auto m=llama_model_load_from_file_ptr(f,p); fclose(f);
 if(!m)throw std::runtime_error(k);
 return llama_model_get_vocab(m);
}
#include <chrono>
struct Key {int32_t ids[8];};
struct Memo {Key key{};int32_t rows[24]{};bool used=false;};
struct Table{
 std::vector<Memo> memo=std::vector<Memo>(1<<17);
 long long us=0,total=0,calls=0,hits=0,misses=0,peak=0;
 nc_engram_state st;
 const llama_vocab *nano=vocab("NS_NANO"), *ds=vocab("NEMOSAND_DONOR_GGUF");
 const uint8_t* data;
 std::vector<int> tag;
 std::vector<float> vals;
 Table():tag(131072,-1),vals(131072*256){
  st.token_map.resize(129280);
  if(!std::ifstream(path("NEMOSAND_TOKEN_MAP"),std::ios::binary).read((char*)st.token_map.data(),129280*8))throw std::runtime_error("map");
  int fd=open(path("NEMOSAND_ENGRAM_FILE"),O_RDONLY);
  if(fd<0||lseek(fd,0,SEEK_END)!=208902215392LL)throw std::runtime_error("engram size");
  data=(const uint8_t*)mmap(nullptr,208902215392LL,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
  if(data==MAP_FAILED)throw std::runtime_error("engram mmap");
  madvise((void*)data,208902215392LL,MADV_RANDOM);
  fprintf(stderr,"NS M4 slot0 8-token donor enabled, nano=%d donor=%d\n",llama_vocab_n_tokens(nano),llama_vocab_n_tokens(ds));
 }
 void run(float*out,const int32_t*h,const int32_t*t,int64_t p,int off,int n){
  auto begin=std::chrono::steady_clock::now();
  auto at=[&](int64_t k){return k<p?h[k]:t[k-p];};
  std::vector<int32_t> ids(n*24,-1),buf(512);
  std::string s;char a[512];
  for(int i=0;i<n;++i){
   int64_t k=p+off+i,l=k;
   while(l>=0&&k-l<8&&!nc_is_nano_control(nano,at(l)))--l;
   if(l==k)continue;
   Key key{};unsigned hash=2166136261u;
   for(int64_t v=l+1;v<=k;v++){key.ids[k-v]=at(v);hash=(hash^unsigned(at(v)))*16777619u;}
   auto& m0=memo[hash&(memo.size()-1)];
   if(m0.used&&memcmp(&key,&m0.key,sizeof key)==0){
    memcpy(ids.data()+i*24,m0.rows,96);++hits;
   } else {
   s.clear();for(++l;l<=k;++l)nc_append_piece(nano,at(l),a,sizeof a,s);
   nc_strip_leading_utf8_cont(s); if(!nc_complete_utf8_end(s))continue;
   auto tok=[&](){return llama_tokenize(ds,s.data(),s.size(),buf.data(),buf.size(),false,false);};
   int m=tok();if(m<0){buf.resize(-m);m=tok();}
   if(!nc_hash_from_ds_ids(st,0,buf.data(),m,ids.data()+i*24))continue;
   m0.key=key;m0.used=true;memcpy(m0.rows,ids.data()+i*24,96);
   }
   for(int j=0;j<24;j++){
    int r=ids[i*24+j];if(r<0||r>=768022850)throw std::runtime_error("engram bounds");
    if(tag[r&131071]!=r){
     ++misses;size_t b=192+272ull*r;
     madvise((void*)(data+(b&~4095ull)),(b&4095)+272,MADV_WILLNEED);
    }
   }
  }
  for(int r:ids){
   if(r<0)memset(out,0,1024);
   else{
    int slot=r&131071; float*v=&vals[slot*256];
    if(tag[slot]!=r){nc_dequant_q8_0_row(data+192+272ull*r,v);tag[slot]=r;}
    memcpy(out,v,1024);
   }
   out+=256;
  }
  auto elapsed=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-begin).count();
  us+=elapsed;total+=n;peak=std::max<long long>(peak,elapsed);
  if(++calls%256==0){fprintf(stderr,"M4 profile windows=256 rows=%lld gather_us=%lld peak_us=%lld suffix_hits=%lld row_misses=%lld\n",total,us,peak,hits,misses);us=total=peak=hits=misses=0;}
  static int debug=0;
  if(debug<5){++debug;fprintf(stderr,"NS donor pos=%ld rows=%d active=%ld last=%d\n",long(p+off),n,long(std::count_if(ids.begin(),ids.end(),[](int r){return r>=0;}))/24,ids.back());}
 }
};
extern "C" void ns_gather(float*out,const int32_t*h,const int32_t*t,int64_t p,int off,int n){
 static Table table;table.run(out,h,t,p,off,n);
}
