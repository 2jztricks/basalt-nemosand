#include "ns_layout.hpp"
#include <basalt/core/tier_policy.hpp>
#include <cassert>
#include <iostream>
#include <random>
#include <numeric>
using namespace basalt::core::policy;
int main() {
    constexpr int original[] = {276,276,276,216,257,152,96,73,128,20,30,39,73,22,104,30,87,20,114,102,70,20,20,36,20,20,58,107,187};
    std::mt19937 rng(32);
    int swaps=0, lanes=0;
    for(int mode=0;mode<=3;++mode)for(int peer=146;peer<=148;++peer){
        basalt::ns_layout::Layout table(mode);
        std::vector<int> owner(peer*29,-1);
        int prim=0,ram=0;
        for(int i=0;i<29;++i){
            int n=table.count(i,peer),lo=table.start(i,peer),hi=table.start(i+1,peer);
            int main=original[i]+peer-n;
            assert(n>0 && hi-lo==n && main>=10 && main<=364 && n+main==original[i]+peer);
            assert(n<=peer+table.max_extra);
            prim+=main;ram+=512-n;
            for(double share:{0.,7./22.,1.,table.share(i,7./22.)}){
                Homes h{};h.peer=n;h.ram=512-n;
                std::vector<int> host;
                int next=lo;
                for(int r=0;r<512;r++){
                    auto place=place_of_rank(h,main,r,share);
                    if(place==Place::Peer){
                        assert(next<hi && r<original[i]+peer);
                        owner.at(next++)=i*512+r;
                    }else{assert(place==Place::Ram);host.push_back(i*512+r);}
                }
                assert(next==hi&&int(host.size())==h.ram);
                for(int trial=0;trial<1000;trial++){
                    ++swaps;
                    int slot=lo+rng()%n;
                    std::swap(owner.at(slot),host.at(rng()%host.size()));
                    assert(owner.at(slot)/512==i);
                }
                host.insert(host.end(),owner.begin()+lo,owner.begin()+hi);
                std::sort(host.begin(),host.end());
                for(int j=0;j<512;j++)assert(host[j]==i*512+j);
                lanes++;
            }
        }
        assert(prim==2929&&ram==(512-peer)*29&&table.start(29,peer)==peer*29);
        for(int i:owner)assert(i>=0);
    }
    std::cout<<lanes<<" placements and "<<swaps<<" exchanges checked\n";
}
