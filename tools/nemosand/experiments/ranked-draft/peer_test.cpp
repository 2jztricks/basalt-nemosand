#define main baseline_main
#include "models/mistral5/decode_copies_test.cpp"
#undef main
#include <cassert>
struct Peers : FakeBackend {
    bool peer_draft() const { return true; }
    int draft_rank(int rank) const { return 511-rank; }
};
int main(){
    if (baseline_main()) return 1;
    DecodeCopiesConfig c{true,1,true,true,false,false,29,28,512,kBlob,true};
    assert(!decode_copies_eligible(c) && decode_copies_eligible(c,true));
    c.slots=2;
    assert(!decode_copies_eligible(c,true));
    for(auto free : {519,672,674,677,787,989,1200,4100}){
        Peers b;
        b.free_vram=free*kMiB;
        b.resident_per_layer=335;
        b.unpinned_draft=true;
        const auto start=b.free_vram;
        DecodeCopiesState st;
        st.enable(kBlob,kPad);
        std::string err;
        for(int i=0;i<8;i++)assert(st.advance(b,err));
        assert(st.ready()==0);
        const auto n=start>672*kMiB+kPad?std::min<uint64_t>(96,(start-672*kMiB-kPad)/kBlob):0;
        assert(b.last_log_experts==n);
        if(!n){assert(!st.active());continue;}
        assert(b.free_vram>=672*kMiB);
        assert(st.held(28)&&!st.held(1));
        assert(st.submit(b,err));
        b.stream_state=CopyQuery::Pending;
        assert(st.advance(b,err)&&!st.ready());
        b.stream_state=CopyQuery::Ready;
        for(int i=0;i<4;i++){assert(st.advance(b,err));assert(st.submit(b,err));}
        assert(st.ready()==(1u<<28));
        for(int i=0;i<512;i++){
            assert((st.get(28,i)!=nullptr)==((size_t)i>=512-n));
            for(int j=0;j<28;j++)assert(!st.get(j,i));
        }
        assert(st.release(b,err)&&b.free_vram==start&&!st.ready()&&!st.get(28,511));
    }
    puts("Ranked peer copy limits and release: PASS");
}
