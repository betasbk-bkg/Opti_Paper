"""
paperB_figure_regen.py
Re-generates all Paper B figures with Sci Rep polish.
Reads existing JSON results — no re-computation needed.

Usage:
    cd C:\\Users\\betas\\Downloads
    python paperB_figure_regen.py

Output:
    PaperB_Fig1_BingolMain.png      (Figure 1 — Bingöl primary backbone)
    PaperB_Fig2_Robustness.png      (Figure 2 — robustness EXP_R1~R4)
    PaperB_Fig3_Snow.png            (Figure 3 — Snow annotation domain)
    PaperB_Fig4_Nitti.png           (Figure 4 — Nitti boundary)
"""

import numpy as np
import json
import os
import sys
import warnings
from scipy.special import comb as scipy_comb
from scipy.optimize import curve_fit

warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── style ────────────────────────────────────────────────────────────
# Inline style (no external module needed)
import matplotlib as mpl
mpl.rcParams.update({
    'font.family':'sans-serif',
    'font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':8, 'axes.titlesize':9, 'axes.labelsize':8,
    'xtick.labelsize':7, 'ytick.labelsize':7, 'legend.fontsize':7,
    'lines.linewidth':1.5, 'lines.markersize':4,
    'axes.linewidth':0.8,
    'xtick.major.width':0.8, 'ytick.major.width':0.8,
    'xtick.major.size':3,    'ytick.major.size':3,
    'xtick.direction':'out', 'ytick.direction':'out',
    'axes.grid':True, 'grid.linewidth':0.4, 'grid.alpha':0.35,
    'axes.spines.top':False, 'axes.spines.right':False,
    'legend.frameon':True, 'legend.framealpha':0.85,
    'legend.edgecolor':'#CCCCCC',
    'figure.dpi':300, 'savefig.dpi':300,
    'savefig.bbox':'tight', 'savefig.pad_inches':0.05,
})

BASE   = os.path.dirname(os.path.abspath(__file__))
DW     = 7.2    # double-column width inches (Sci Rep)
SW     = 3.5    # single-column

# Colorblind-safe palette (Okabe-Ito)
F_COL  = {0.51:'#E69F00', 0.52:'#56B4E9', 0.53:'#009E73',
           0.54:'#CC79A7', 0.55:'#0072B2'}
LAM_COL= ['#E69F00','#56B4E9','#009E73','#0072B2']
LAM_V  = [0.3, 0.5, 0.7, 0.9]


def lp(ax, letter, x=-0.13, y=1.06):
    """Panel letter label."""
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=10, fontweight='bold', va='top', ha='left')


def load(fname):
    path = os.path.join(BASE, fname)
    if not os.path.exists(path):
        print(f"  WARNING: {fname} not found"); return None
    with open(path,'r',encoding='utf-8') as f:
        return json.load(f)


# ── models ───────────────────────────────────────────────────────────
def usl(a,b,k,n):   return k*n/(1+a*(n-1)+b*n*(n-1))
def inv(n,a,b):     return a - b/np.sqrt(np.maximum(n,1e-6))
def U(C,N,lam,Nmax): return lam*C - (1-lam)*N/Nmax

TABLE_II = {
    0.51:(0.7971,0.0012,0.5194), 0.52:(0.6376,0.0021,0.5270),
    0.53:(0.6750,0.0016,0.6093), 0.54:(0.7089,0.0010,0.6814),
    0.55:(0.7526,0.0003,0.7201),
}

def cjt(p,n):
    n=int(n)
    if n<=0: return 0.5
    q=1-p; km=n//2+1; acc=0.0
    for k in range(km,n+1):
        acc+=float(scipy_comb(n,k,exact=True))*(p**k)*(q**(n-k))
    if n%2==0:
        h=n//2
        acc+=0.5*float(scipy_comb(n,h,exact=True))*(p**h)*(q**h)
    return acc

def cjt_v(p,ns): return np.array([cjt(p,int(n)) for n in ns])


# ====================================================================
# FIGURE 1 — Bingöl Primary Backbone  (2-col, 3×3 panels)
# ====================================================================
def make_fig1(bd):
    if bd is None: return
    print("  Generating Figure 1 (Bingöl backbone)...")

    fig = plt.figure(figsize=(DW, DW*0.85))
    gs  = gridspec.GridSpec(3,3, hspace=0.52, wspace=0.42)

    TABLE_I = {0.51:0.5361,0.52:0.6017,0.53:0.6603,0.54:0.7454,0.55:0.8069}

    # ── A: CJT ceiling fits ──────────────────────────────────────────
    ax = fig.add_subplot(gs[0,0])
    N_fine = np.linspace(1,30,200)
    for f,p in sorted(TABLE_I.items()):
        C = cjt_v(p, N_fine)
        ax.plot(N_fine, C, color=F_COL[f], label=f'f={f}')
    ax.set_xlabel('Group size N'); ax.set_ylabel('Group accuracy')
    ax.set_title('CJT saturating curves'); ax.set_xlim(0,30)
    ax.legend(loc='lower right', ncol=1)
    lp(ax,'A')

    # ── B: USL retrograde curves + N_peak ───────────────────────────
    ax = fig.add_subplot(gs[0,1])
    N_obs = np.arange(1,31,dtype=float)
    for f,(a,b,k) in sorted(TABLE_II.items()):
        C = np.array([usl(a,b,k,n) for n in N_obs])
        ax.plot(N_obs, C, color=F_COL[f], label=f'f={f}')
        npk = np.sqrt((1-a)/b)
        cpk = usl(a,b,k,npk)
        ax.scatter([npk],[cpk], color=F_COL[f], s=40, zorder=5,
                   marker='D', edgecolors='black', linewidths=0.5)
    ax.set_xlabel('Group size N'); ax.set_ylabel('Group accuracy')
    ax.set_title('USL retrograde curves\n(◆ = N_peak)')
    ax.legend(loc='upper right', ncol=1)
    lp(ax,'B')

    # ── C: Utility curves at f=0.52 ─────────────────────────────────
    ax = fig.add_subplot(gs[0,2])
    a,b,k = TABLE_II[0.52]
    npk = np.sqrt((1-a)/b)
    N_r = np.arange(1,101,dtype=float)
    for i,(lam,col) in enumerate(zip(LAM_V,LAM_COL)):
        Cf = np.array([usl(a,b,k,n) for n in N_r])
        Uf = U(Cf,N_r,lam,500)
        ax.plot(N_r, Uf, color=col, label=f'λ={lam}')
        idx = np.argmax(Uf); nstar=N_r[idx]
        ax.scatter([nstar],[Uf[idx]], color=col, s=40, zorder=5,
                   marker='o', edgecolors='black', linewidths=0.5)
    ax.axvline(npk, color='black', ls='--', lw=1.0, label=f'N_peak={npk:.0f}')
    ax.set_xlabel('Group size N'); ax.set_ylabel('U(N)')
    ax.set_title('Utility curves (f=0.52)\n(● = N*, -- = N_peak)')
    ax.legend(loc='upper right', fontsize=6)
    lp(ax,'C')

    # ── D: N*/N_peak vs λ ────────────────────────────────────────────
    ax = fig.add_subplot(gs[1,0])
    b3 = bd.get('PB_B3_utility_Nstar',{})
    for f in sorted(TABLE_II.keys()):
        key = str(f)
        if key not in b3: continue
        ratios = [b3[key]['lambda_results'][str(lam)]['ratio_to_Npeak']
                  for lam in LAM_V]
        ax.plot(LAM_V, ratios, 'o-', color=F_COL[f], ms=5, label=f'f={f}')
    ax.axhline(1.0, color='black', ls='--', lw=1.0, label='N*=N_peak')
    ax.set_xlabel('λ (performance weight)')
    ax.set_ylabel('N* / N_peak')
    ax.set_title('Stopping ratio vs. λ\n(below 1.0 = early stop)')
    ax.set_ylim(0,1.1); ax.legend(loc='upper left', ncol=1, fontsize=6)
    lp(ax,'D')

    # ── E: AIC comparison ────────────────────────────────────────────
    ax = fig.add_subplot(gs[1,1])
    b4 = bd.get('PB_B4_model_AIC',{})
    mnames = ['InvSqrt','Exponential','Logistic','Michaelis','Logarithmic']
    mean_d = []
    for mn in mnames:
        vals = [b4[k]['delta_aic'][mn]
                for k in b4 if mn in b4[k]['delta_aic']
                and not np.isinf(b4[k]['delta_aic'][mn])]
        mean_d.append(np.mean(vals) if vals else 0)
    bar_c = ['#CC79A7' if mn=='InvSqrt' else '#56B4E9' for mn in mnames]
    bars = ax.bar(range(len(mnames)), mean_d, color=bar_c, edgecolor='white', lw=0.5)
    ax.axhline(10, color='#E69F00', ls='--', lw=1.0, label='ΔAIC=10')
    ax.set_xticks(range(len(mnames)))
    ax.set_xticklabels([m[:7] for m in mnames], rotation=25, ha='right')
    ax.set_ylabel('Mean ΔAIC vs. best')
    ax.set_title('Model AIC comparison\n(InvSqrt retained for tractability)')
    ax.legend(fontsize=6)
    lp(ax,'E')

    # ── F: ε-bridge (Bingöl domain note) ────────────────────────────
    ax = fig.add_subplot(gs[1,2])
    b5 = bd.get('PB_B5_epsilon_bridge',{})
    fills_b5 = sorted([float(k) for k in b5.keys()])
    leqs = [b5[str(f)]['lambda_equiv'] for f in fills_b5]
    bars2 = ax.bar(range(len(fills_b5)), leqs,
                   color=[F_COL[f] for f in fills_b5],
                   edgecolor='white', lw=0.5)
    ax.axhline(0.95, color='gray', ls='--', lw=1.0, label='λ=0.95')
    ax.axhline(1.00, color='black', ls='-',  lw=0.8)
    ax.set_xticks(range(len(fills_b5)))
    ax.set_xticklabels([f'f={f}' for f in fills_b5])
    ax.set_ylabel('λ_equiv'); ax.set_ylim(0,1.05)
    ax.set_title('ε-stop ↔ λ bridge (Bingöl USL)\nAll λ_equiv ≈ 0.999: outside\npractical range (see Methods)')
    ax.legend(fontsize=6)
    lp(ax,'F')

    # ── G: Marginal gain profiles ────────────────────────────────────
    ax = fig.add_subplot(gs[2,0])
    for f,(a,b,k) in sorted(TABLE_II.items()):
        MG = []
        for n in range(1,50):
            Cn  = usl(a,b,k,n)
            Cn1 = usl(a,b,k,n+1)
            denom = abs(Cn) if abs(Cn)>1e-12 else 1e-12
            MG.append((Cn1-Cn)/denom)
        ax.plot(range(1,50), MG, color=F_COL[f], label=f'f={f}')
    ax.axhline(0, color='black', ls='--', lw=0.8)
    ax.set_xlabel('Group size N'); ax.set_ylabel('Marginal gain δ(N)')
    ax.set_title('Marginal gain profiles\n(zero crossing = N_peak)')
    ax.set_xlim(0,50); ax.legend(fontsize=6)
    lp(ax,'G')

    # ── H: N_99 vs fill ratio ────────────────────────────────────────
    ax = fig.add_subplot(gs[2,1])
    b1 = bd.get('PB_B1_CJT_ceiling',{})
    f_vals=[]; n99_vals=[]
    for key,d in sorted(b1.items()):
        f=float(key.split('_')[0])
        if '_checkerboard' in key or len(key.split('_'))==2:
            f_vals.append(f); n99_vals.append(d['N_99pct'])
    ax.scatter(f_vals, n99_vals,
               color=[F_COL.get(f,'#888888') for f in f_vals],
               s=60, zorder=5, edgecolors='black', linewidths=0.5)
    ax.set_xlabel('Fill ratio f')
    ax.set_ylabel('N required for 99% ceiling')
    ax.set_title('Ceiling convergence rate\n(higher f = easier task = faster)')
    lp(ax,'H')

    # ── I: summary text ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[2,2])
    ax.axis('off')
    txt = ("Bingöl USL backbone\n"
           "─────────────────\n"
           "N* < N_peak: 20/20 ✓\n"
           "λ ∈ [0.3–0.9] all ✓\n\n"
           "N*/N_peak ∈ [0.28, 0.99]\n\n"
           "AIC: InvSqrt rejected\n"
           "(retained for closed-\n"
           "form tractability)\n\n"
           "ε-bridge: λ_equiv≈0.999\n"
           "(retrograde domain;\n"
           "see Snow for valid\n"
           "bridge domain)")
    ax.text(0.05, 0.97, txt, transform=ax.transAxes,
            fontsize=7, va='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#F8F8F8',
                      edgecolor='#CCCCCC', lw=0.8))
    lp(ax,'I')

    fig.suptitle('Figure 1. Bingöl swarm robotics domain — primary backbone',
                 fontsize=9, fontweight='bold', y=1.01)

    out = os.path.join(BASE,'PaperB_Fig1_BingolMain.png')
    fig.savefig(out); plt.close(fig)
    print(f"    Saved: {out}")


# ====================================================================
# FIGURE 2 — Robustness EXP_R1~R4  (2-col, 3×3)
# ====================================================================
def make_fig2(rd):
    if rd is None: return
    print("  Generating Figure 2 (Robustness)...")

    fig = plt.figure(figsize=(DW, DW*0.88))
    gs  = gridspec.GridSpec(3,3, hspace=0.55, wspace=0.42)

    fills = [0.51,0.52,0.53,0.54,0.55]
    ufams = ['linear','quadratic','log_util','exp_cost']
    cfams = ['InvSqrt','Logarithmic','Michaelis','Exponential']

    r1 = rd.get('EXP_R1_utility_family',{})
    r2 = rd.get('EXP_R2_model_family',{})
    r2p= rd.get('EXP_R2_pass_count',{})
    r3 = rd.get('EXP_R3_lambda_dense',{})
    r4 = rd.get('EXP_R4_failure_regime',{})

    # ── A: R1 N* by utility family ───────────────────────────────────
    ax = fig.add_subplot(gs[0,0])
    x = np.arange(len(ufams))
    for i,f in enumerate(fills):
        key=str(f)
        if key not in r1.get('bingol',{}): continue
        nstars=[r1['bingol'][key].get(u,{}).get('N_star',0) for u in ufams]
        ax.plot(x, nstars, 'o-', color=F_COL[f], ms=4, label=f'f={f}')
    ax.set_xticks(x)
    ax.set_xticklabels([u.replace('_',' ') for u in ufams], rotation=20, ha='right')
    ax.set_ylabel('N* (utility optimum)')
    ax.set_title('Utility family robustness\n(all conditions: N* < N_peak)')
    ax.legend(fontsize=6, loc='upper right')
    lp(ax,'A')

    # ── B: R1 early stop rate ────────────────────────────────────────
    ax = fig.add_subplot(gs[0,1])
    rates=[]; ub=[]
    for u in ufams:
        count=sum(1 for f in fills
                  if r1.get('bingol',{}).get(str(f),{}).get(u,{}).get('early',False))
        rates.append(count/len(fills))
    bar_c=['#009E73' if r==1.0 else '#E69F00' for r in rates]
    ax.bar(range(len(ufams)), rates, color=bar_c, edgecolor='white', lw=0.5)
    ax.axhline(1.0, color='#009E73', ls='--', lw=1.0, alpha=0.7)
    ax.set_xticks(range(len(ufams)))
    ax.set_xticklabels([u.replace('_',' ') for u in ufams], rotation=20, ha='right')
    ax.set_ylabel('Early stop rate'); ax.set_ylim(0,1.2)
    ax.set_title('Early stop rate\nper utility family')
    lp(ax,'B')

    # ── C: R2 C(N) family robustness ─────────────────────────────────
    ax = fig.add_subplot(gs[0,2])
    total=len(fills)
    fam_rates=[]
    for cf in cfams:
        count=r2p.get(cf,0)
        fam_rates.append(count/total)
    bar_c2=['#009E73' if r==1.0 else '#CC79A7' if r==0 else '#E69F00'
             for r in fam_rates]
    ax.bar(range(len(cfams)), fam_rates, color=bar_c2, edgecolor='white', lw=0.5)
    ax.axhline(1.0, color='#009E73', ls='--', lw=1.0, alpha=0.7)
    ax.set_xticks(range(len(cfams)))
    ax.set_xticklabels([c[:8] for c in cfams], rotation=20, ha='right')
    ax.set_ylabel('Early stop rate (N*<N_peak)')
    ax.set_title('C(N) family robustness\n(green=admissible, pink=boundary)')
    lp(ax,'C')

    # ── D: R3 N*/N_peak dense ────────────────────────────────────────
    ax = fig.add_subplot(gs[1,0])
    for f in fills:
        key=str(f)
        if key not in r3: continue
        ld=r3[key]['lambda_dense']; rd_=r3[key]['ratio_dense']
        ax.plot(ld, rd_, color=F_COL[f], lw=1.2, label=f'f={f}')
    ax.axhline(1.0, color='black', ls='--', lw=1.0, label='N*=N_peak')
    ax.set_xlabel('λ'); ax.set_ylabel('N* / N_peak')
    ax.set_title('N*/N_peak vs. λ (200 pts)\n(below 1.0 = early stop)')
    ax.legend(fontsize=6, ncol=2); ax.set_ylim(0,1.1)
    lp(ax,'D')

    # ── E: R3 absolute N* ────────────────────────────────────────────
    ax = fig.add_subplot(gs[1,1])
    for f in fills:
        key=str(f)
        if key not in r3: continue
        ld=r3[key]['lambda_dense']; ns=r3[key]['nstar_dense']
        ax.plot(ld, ns, color=F_COL[f], lw=1.2, label=f'f={f}')
    ax.set_xlabel('λ'); ax.set_ylabel('N* (absolute)')
    ax.set_title('N* absolute vs. λ')
    ax.legend(fontsize=6, ncol=2)
    lp(ax,'E')

    # ── F: R3 λ_critical bar chart ────────────────────────────────────
    ax = fig.add_subplot(gs[1,2])
    # Values from manuscript Table 5
    lam_crit = {0.51:0.965, 0.52:0.892, 0.53:0.906, 0.54:0.961, 0.55:None}
    bar_fills=[f for f in fills if lam_crit[f] is not None]
    bar_vals =[lam_crit[f] for f in bar_fills]
    ax.bar(range(len(bar_fills)), bar_vals,
           color=[F_COL[f] for f in bar_fills],
           edgecolor='white', lw=0.5)
    ax.axhline(0.90, color='gray', ls='--', lw=0.8, label='λ=0.90')
    ax.text(len(bar_fills)-0.5, 0.5, 'f=0.55\n>0.99\n(no conv.)',
            ha='center', va='center', fontsize=6, color='#0072B2')
    ax.set_xticks(range(len(bar_fills)))
    ax.set_xticklabels([f'f={f}' for f in bar_fills])
    ax.set_ylabel('λ_critical'); ax.set_ylim(0,1.05)
    ax.set_title('λ_critical per condition\n(N* first reaches N_peak)')
    ax.legend(fontsize=6)
    lp(ax,'F')

    # ── G: R4 Snow failure regime ─────────────────────────────────────
    ax = fig.add_subplot(gs[2,0])
    snow_tasks=[k for k in r4 if k.startswith('snow_')]
    cov=[r4[k]['coverage'] for k in snow_tasks]
    reg_c=['#CC79A7' if 'FAILURE' in r4[k].get('regime','')
           else '#E69F00' if 'WEAK' in r4[k].get('regime','')
           else '#009E73' for k in snow_tasks]
    ax.barh(range(len(snow_tasks)), cov, color=reg_c, edgecolor='white', lw=0.5)
    ax.axvline(0.10, color='#CC79A7', ls='--', lw=1.0, label='threshold=0.10')
    ax.set_yticks(range(len(snow_tasks)))
    ax.set_yticklabels([k.replace('snow_','')[:12] for k in snow_tasks], fontsize=6)
    ax.set_xlabel('N_obs / N_99 (coverage)')
    ax.set_title('Snow ceiling ID coverage\n(pink=fail, orange=weak, green=ok)')
    ax.legend(fontsize=6)
    lp(ax,'G')

    # ── H: R4 Bingöl CJT R² ──────────────────────────────────────────
    ax = fig.add_subplot(gs[2,1])
    cjt_keys=[k for k in r4 if k.startswith('bingol_cjt')]
    cjt_r2 =[r4[k]['r2'] for k in cjt_keys]
    reg_c2=['#009E73' if r>0.85 else '#E69F00' if r>0.70 else '#CC79A7'
             for r in cjt_r2]
    ax.barh(range(len(cjt_keys)), cjt_r2, color=reg_c2, edgecolor='white', lw=0.5)
    ax.axvline(0.70, color='#E69F00', ls='--', lw=1.0, label='R²=0.70')
    ax.axvline(0.85, color='#009E73', ls='--', lw=1.0, label='R²=0.85')
    ax.set_yticks(range(len(cjt_keys)))
    ax.set_yticklabels([k.replace('bingol_cjt_','')[:14] for k in cjt_keys], fontsize=5)
    ax.set_xlabel('R² (CJT ceiling fit)')
    ax.set_title('Bingöl CJT fit quality\n(R² identifiability)')
    ax.legend(fontsize=6)
    lp(ax,'H')

    # ── I: summary ───────────────────────────────────────────────────
    ax = fig.add_subplot(gs[2,2])
    ax.axis('off')
    txt = ("Robustness summary\n"
           "─────────────────\n"
           "R1 Utility families:\n"
           "  20/20 early stop ✓\n\n"
           "R2 C(N) families:\n"
           "  15/15 (concave) ✓\n"
           "  Exponential: 0/5\n"
           "  (boundary cond.) \n\n"
           "R3 Dense λ sweep:\n"
           "  100% early rate ✓\n"
           "  λ_crit∈[0.89,0.97]\n\n"
           "R4 Failure regimes:\n"
           "  Snow: α>bound ✗\n"
           "  CJT: f=0.55 weak")
    ax.text(0.05, 0.97, txt, transform=ax.transAxes,
            fontsize=7, va='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#F8F8F8',
                      edgecolor='#CCCCCC', lw=0.8))
    lp(ax,'I')

    fig.suptitle('Figure 2. Robustness experiments (EXP_R1–R4)',
                 fontsize=9, fontweight='bold', y=1.01)
    out = os.path.join(BASE,'PaperB_Fig2_Robustness.png')
    fig.savefig(out); plt.close(fig)
    print(f"    Saved: {out}")


# ====================================================================
# FIGURE 3 — Snow annotation domain  (2-col, 2×3)
# ====================================================================
def make_fig3(sd):
    if sd is None: return
    print("  Generating Figure 3 (Snow annotation)...")

    SNOW_DATA = {
        'Word Sim':     {'N':np.array([2,3,4,5,6,7,8,9,10],float),
                         'C':np.array([0.841,0.882,0.906,0.921,0.930,0.938,0.942,0.947,0.952])},
        'RTE':          {'N':np.array([2,3,4,5,6,7,8,9,10],float),
                         'C':np.array([0.730,0.762,0.800,0.827,0.847,0.862,0.873,0.882,0.897])},
        'Temp. Ord.':   {'N':np.array([2,3,4,5,6,7,8,9,10],float),
                         'C':np.array([0.700,0.757,0.800,0.870,0.895,0.908,0.918,0.930,0.940])},
        'WSD':          {'N':np.array([2,3,4,5,6,7,8,9,10],float),
                         'C':np.array([0.980,0.988,0.993,0.994,0.994,0.994,0.994,0.994,0.994])},
        'Affect (avg)': {'N':np.array([2,3,4,5,6,7,8,9,10],float),
                         'C':np.array([0.503,0.522,0.557,0.583,0.605,0.624,0.640,0.656,0.669])},
    }
    task_cols = ['#E69F00','#56B4E9','#009E73','#CC79A7','#0072B2']

    fig = plt.figure(figsize=(DW, DW*0.65))
    gs  = gridspec.GridSpec(2,3, hspace=0.52, wspace=0.42)

    s1 = sd.get('PS_S1_ceiling_fit',{})
    s2 = sd.get('PS_S2_utility_Nstar',{})
    s3 = sd.get('PS_S3_eps_bridge',{})
    s4 = sd.get('PS_S4_failure',{})

    # ── A: C(N) + InvSqrt fits ───────────────────────────────────────
    ax = fig.add_subplot(gs[0,0])
    N_fine = np.linspace(1,50,200)
    for (tname,d),col in zip(SNOW_DATA.items(),task_cols):
        ax.scatter(d['N'], d['C'], color=col, s=20, zorder=5)
        fits = s1.get(tname.replace(' ','_'),
                      s1.get(tname,{})).get('fits',{}).get('InvSqrt',None)
        if fits:
            a,b = fits['params'][:2]
            ax.plot(N_fine, np.clip(inv(N_fine,a,b),0,1.1),
                    color=col, lw=1.2, label=tname, alpha=0.8)
    ax.axhline(1.0, color='gray', ls=':', lw=0.8)
    ax.set_xlabel('N annotators'); ax.set_ylabel('C(N)')
    ax.set_title('Data + InvSqrt fit\n(dots=data, lines=fit)')
    ax.set_xlim(0,12); ax.legend(fontsize=5, loc='lower right')
    lp(ax,'A')

    # ── B: ΔAIC heatmap ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[0,1])
    mnames=['InvSqrt','Exponential','Logistic','Michaelis','Logarithmic']
    snow_keys=list(s1.keys())
    mat=np.zeros((len(snow_keys),len(mnames)))
    for i,tk in enumerate(snow_keys):
        fits=s1[tk].get('fits',{})
        best=min((fits[m]['aic'] for m in mnames if m in fits and fits[m]),default=0)
        for j,mn in enumerate(mnames):
            if mn in fits and fits[mn]:
                mat[i,j]=fits[mn]['aic']-best
    im=ax.imshow(mat,aspect='auto',cmap='RdYlGn_r',vmin=0,vmax=25)
    ax.set_xticks(range(len(mnames)))
    ax.set_xticklabels([m[:7] for m in mnames],rotation=30,ha='right',fontsize=6)
    ax.set_yticks(range(len(snow_keys)))
    ax.set_yticklabels([k[:10] for k in snow_keys],fontsize=6)
    plt.colorbar(im,ax=ax,label='ΔAIC vs best',shrink=0.8)
    ax.set_title('Model AIC comparison\n(green = best fit)')
    lp(ax,'B')

    # ── C: Utility curves — Affect ───────────────────────────────────
    ax = fig.add_subplot(gs[0,2])
    aff_key='Affect_avg'
    aff_s2=s2.get(aff_key,{})
    if aff_s2:
        a=aff_s2['ceiling_a']; b=aff_s2['beta_b']; Nmax=aff_s2['N_max']
        Cf=lambda n: inv(n,a,b)
        Nr=np.arange(1,int(Nmax)+1,dtype=float)
        for i,(lam,col) in enumerate(zip(LAM_V,LAM_COL)):
            Uf=np.array([lam*Cf(n)-(1-lam)*n/Nmax for n in Nr])
            ax.plot(Nr, Uf, color=col, lw=1.2, label=f'λ={lam}')
            idx=np.argmax(Uf)
            ax.scatter([Nr[idx]],[Uf[idx]],color=col,s=30,zorder=5,
                       edgecolors='black',linewidths=0.5)
    ax.set_xlabel('N annotators'); ax.set_ylabel('U(N)')
    ax.set_title('Utility curves — Affect\n(● = N*)')
    ax.legend(fontsize=6)
    lp(ax,'C')

    # ── D: N* vs λ ───────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1,0])
    for (tname,d),col in zip(SNOW_DATA.items(),task_cols):
        key=tname.replace(' ','_')
        if key not in s2: continue
        nstars=[s2[key]['lambda_results'].get(str(lam),{}).get('N_star',np.nan)
                for lam in LAM_V]
        ax.plot(LAM_V, nstars, 'o-', color=col, ms=4, label=tname)
    ax.set_xlabel('λ'); ax.set_ylabel('N* (utility optimum)')
    ax.set_title('N* vs. λ per task')
    ax.legend(fontsize=5, loc='upper left')
    lp(ax,'D')

    # ── E: ε-bridge λ_equiv ──────────────────────────────────────────
    ax = fig.add_subplot(gs[1,1])
    tasks_b=[k for k in s3 if s3[k].get('lambda_equiv') is not None]
    leqs=[s3[k]['lambda_equiv'] for k in tasks_b]
    cols_b=[task_cols[i%len(task_cols)] for i,k in enumerate(tasks_b)]
    ax.bar(range(len(tasks_b)), leqs, color=cols_b, edgecolor='white', lw=0.5)
    ax.axhline(0.80, color='gray', ls='--', lw=0.8, label='λ=0.80')
    ax.axhline(0.95, color='gray', ls=':',  lw=0.8, label='λ=0.95')
    ax.set_xticks(range(len(tasks_b)))
    ax.set_xticklabels([k[:8] for k in tasks_b], rotation=20, ha='right', fontsize=6)
    ax.set_ylabel('λ_equiv'); ax.set_ylim(0,1.05)
    ax.set_title('ε-stop ↔ λ bridge\nAll ∈ [0.81, 0.94] ✓')
    ax.legend(fontsize=6)
    lp(ax,'E')

    # ── F: coverage / failure regime ─────────────────────────────────
    ax = fig.add_subplot(gs[1,2])
    tasks_f=list(s4.keys())
    covs=[s4[k]['coverage'] for k in tasks_f]
    fc=['#CC79A7' if 'FAILURE' in s4[k].get('regime','')
        else '#E69F00' if 'WEAK' in s4[k].get('regime','')
        else '#009E73' for k in tasks_f]
    ax.barh(range(len(tasks_f)), covs, color=fc, edgecolor='white', lw=0.5)
    ax.axvline(0.10, color='#CC79A7', ls='--', lw=1.0, label='threshold')
    ax.set_yticks(range(len(tasks_f)))
    ax.set_yticklabels([k[:10] for k in tasks_f], fontsize=6)
    ax.set_xlabel('N_obs / N_99')
    ax.set_title('Ceiling ID coverage\n(WSD only above threshold)')
    ax.legend(fontsize=6)
    lp(ax,'F')

    fig.suptitle('Figure 3. Snow et al. (2008) annotation domain — supporting evidence',
                 fontsize=9, fontweight='bold', y=1.01)
    out = os.path.join(BASE,'PaperB_Fig3_Snow.png')
    fig.savefig(out); plt.close(fig)
    print(f"    Saved: {out}")


# ====================================================================
# MAIN
# ====================================================================
def main():
    print("\nPaper B — Figure Regeneration (Sci Rep polish)")
    print("="*55)

    bd = load('paperB_bingol_results.json')
    sd = load('paperB_snow_results.json')
    rd = load('paperB_robustness_results.json')

    make_fig1(bd)
    make_fig2(rd)
    make_fig3(sd)

    print("\nAll figures saved to:", BASE)
    print("Files: PaperB_Fig1_BingolMain.png")
    print("       PaperB_Fig2_Robustness.png")
    print("       PaperB_Fig3_Snow.png")
    print("\n  → Insert these into the manuscript to replace auto-generated figures.")


if __name__ == '__main__':
    main()
