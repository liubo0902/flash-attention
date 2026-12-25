"""Audit added lines using final-file line numbers in the performance delta."""
import collections,csv,re,subprocess,sys
from pathlib import Path
def count(repo,a,b,out):
    sections={
     'reverse':{'flash_api.cpp':'2689-2694 2699-2708 2752 2754-2758 2821 2832-2841 2862-2864',
        'flash_bwd_launch_template.h':'80-92 169 218-227','mainloop_bwd_sm80.hpp':'936-938 949-954 1690-1699 1725-1734 2033-2045 2174-2185 2418-2429 2494-2519 2543-2549'},
     'wait':{'mainloop_bwd_sm80.hpp':'1804-1808 2025-2032 2046-2055 2058-2063 2086-2094 2251-2261 2282-2288 2410'},
     'batch':{'flash.h':'231','flash_api.cpp':'2724-2734','mainloop_bwd_sm80.hpp':'1795-1799 2296-2302 2404-2409'},
     'stripe':{'flash.h':'255-263','flash_api.cpp':'2274-2282 2303-2316',
        'flash_bwd_launch_template.h':'421-422','mainloop_bwd_sm80.hpp':'1777-1794 1800-1803 2095-2123 2388-2395',
        'flash_bwd_postprocess_kernel.h':'240-263 285-290'},
     'raw':{'flash.h':'232-254','flash_api.cpp':'2283-2302 2759',
         'flash_bwd_launch_template.h':'94-102 189','mainloop_bwd_sm80.hpp':'1037-1052 2186-2202',
         'flash_bwd_postprocess_kernel.h':'231-239 282-284'},
     'epilogue':{'epilogue_bwd.hpp':'730-858','flash_bwd_preprocess_kernel.h':'299-324','flash_api.cpp':'2683-2684 2737-2745 2750-2751 2823-2831 2856',
        'flash_bwd_launch_template.h':'103-111 195-203 235-243 382-402'},
     'kv_post':{'flash_bwd_launch_template.h':'648-662','flash_bwd_postprocess_kernel.h':'431-448'},
     'fixed_order':{'flash_bwd_launch_template.h':'410-420 423-444 489-498','tile_scheduler.hpp':'952-953 976-997 1016-1047','flash_api.cpp':'2735-2736 2753'},
     'compact':{'flash.h':'205-222','flash_bwd_launch_template.h':'154-157 371-373 473-482','tile_scheduler.hpp':'999-1006 1051-1056'},
     'packed_order':{'flash_api.cpp':'2695-2698','flash_bwd_launch_template.h':'445-472 483-488','tile_scheduler.hpp':'1007-1012 1057-1064'},
     'packed_io':{'flash_api.cpp':'2770-2773 2868-2871','flash_bwd_launch_template.h':'158-165 204-212 572-593 632-647',
          'flash_bwd_preprocess_kernel.h':'269-298','flash_bwd_postprocess_kernel.h':'404-430'}}
    labels={}
    for k,v in sections.items():
        for f,z in v.items():
            for span in z.split():
                u=span.split('-')
                for j in range(int(u[0]),int(u[-1])+1):
                    assert (f,j) not in labels,(f,j)
                    labels[f,j]=k
    changes=subprocess.check_output(['git','-C',str(repo),'diff','-U0',a,b,'--','hopper'],text=True)
    adds=collections.Counter();dels=collections.Counter()
    with open(out,'w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['path','added_line','assigned_to'])
        for s in changes.splitlines():
            if s.startswith('+++ b/'):
                path=s[6:]; f=Path(path).name
            elif s.startswith('@@ '):
                j=int(re.search(r'\+(\d+)',s)[1])
            elif s.startswith('+'):
                label=labels.get((f,j),'tests' if f=='test_flash_attn.py' else 'shared')
                adds[label]+=1
                w.writerow([path,j,label]);j+=1
            elif s.startswith('-') and not s.startswith('--- '):dels[f]+=1
    numstat=subprocess.check_output(['git','-C',str(repo),'diff','--numstat',a,b,'--','hopper'],text=True)
    assert sum(adds.values())==sum(int(x.split()[0]) for x in numstat.splitlines())
    assert sum(dels.values())==sum(int(x.split()[1]) for x in numstat.splitlines())
    return adds,dels
if __name__=='__main__':print(count(*sys.argv[1:]))
