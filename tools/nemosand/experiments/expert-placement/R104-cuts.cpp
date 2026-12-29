#include "protect.hpp"
#include "ns_layout.hpp"
#include <cassert>
#include <iostream>
using namespace basalt::ns_layout;
struct Plan {
    std::vector<int> layer, depth;
    std::vector<int32_t> ids;
    explicit Plan(bool shifted) {
        for(int i=0;i<29;++i) {
            for(int j=0;j<r86_base[i]-(shifted?Layout::shift(i):0);++j) {
                layer.push_back(i); depth.push_back(j); ids.push_back(ids.size());
            }
        }
        std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return depth[a]<depth[b];});
    }
};
int main(){
    Plan base(false),alt(true);
    const auto orig=alt.ids;
    assert(reserve_draft(alt.ids,alt.layer));
    std::array<int,29> live{};
    int draft=0,pos=0;
    for(int k=0;k<2929;k++) {
        const int id=alt.ids[k];
        const int i=alt.layer[id];
        assert(live[28]==draft);
        assert(live[i]++==alt.depth[id]);
        draft+=base.layer[base.ids[k]]==28;
        if(i!=28) {
            while(alt.layer[orig[pos]]==28) ++pos;
            assert(orig[pos++]==id);
        }
        if(k==2448)assert(live[28]==168);
        if(k==2528)assert(live[28]==181);
    }
    assert(live[28]==187 && draft==187);
    auto again=alt.ids;
    assert(reserve_draft(again,alt.layer) && again==alt.ids);
    again.pop_back();assert(!reserve_draft(again,alt.layer));
    std::cout<<"all 2930 cut points match, per-layer prefixes intact, other ranks stable"<<std::endl;
}
