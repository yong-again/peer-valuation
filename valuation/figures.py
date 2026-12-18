"""Render report figures from aggregate CSVs, with an English font fallback."""

import matplotlib
import pandas as pd
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(res, out):
    out.mkdir(parents=True, exist_ok=True)
    preferred = ("UnDotum", "NanumGothic", "Noto Sans CJK KR", "Malgun Gothic", "AppleGothic")
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in preferred if name in available), None)
    plt.rcParams.update({'font.family': font or 'DejaVu Sans', 'font.size': 7.3, 'axes.linewidth': .5,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.width': .5,
                         'ytick.major.width': .5, 'pdf.fonttype': 42, 'axes.axisbelow': True,
                         'axes.labelpad': 2, 'legend.frameon': False, 'grid.linewidth': .4,
                         'grid.color': '#d7dce0', 'axes.edgecolor': '#61717b'})
    navy, orange, teal, gray = '#154e8b', '#bc4c11', '#087b70', '#65717c'
    fig, ax = plt.subplots(figsize=(3.26, 1.38))
    curve = pd.read_csv(res / 'peer_k_curve.csv')
    for label, name, c, marker, ls in [
            ('Financial top-k', '재무', navy, 'o', '-'), ('Text top-k', '텍스트', orange, 's', '--'),
            ('Hybrid top-k', '결합', teal, '^', '-.')]:
        d = curve[curve.set == label]
        ax.plot(d.k, d.MdAE, color=c, ls=ls, marker=marker, ms=3, lw=1.05,
                label=name if font else label.split()[0], markeredgewidth=.5, markeredgecolor='white')
    med = pd.read_csv(res / 'peer_metrics.csv').query("split=='coldstart' and method=='KSIC2'").MdAE.item()
    ax.axhline(med, color=gray, linestyle=':', lw=1.1, label='KSIC2 기준' if font else 'KSIC2')
    low, high = ax.get_ylim()
    limits = (min(.238, low), max(.401, high))
    ax.set(xlim=(0, 31), ylim=limits, xticks=sorted(curve.k.unique()),
           yticks=[.25, .30, .35, .40], ylabel='MdAE', xlabel='비교기업 수 (k)' if font else 'Number of peers (k)')
    ax.grid(axis='y')
    ax.legend(loc='upper right', fontsize=6.8, ncol=2, handlelength=2.2, columnspacing=.9, handletextpad=.45)
    fig.subplots_adjust(left=.169, bottom=.255, top=.943, right=.975)
    fig.savefig(out / 'peer_count.pdf')
    fig.savefig(out / 'peer_count.png', dpi=220)
    plt.close(fig)

    names = {'log_assets': '총자산의 자연로그', 'lev': '부채 / 총자산', 'div_ta': '배당금 / 평균 총자산',
             'rev_g': '매출 증가율', 'capex_int': '유형자산 취득액 / 매출', 'firm_age': '업력',
             'div_payer': '배당 여부', 'inv_share': '투자 비중', 'buy_ta': '자기주식 취득액 / 평균 총자산',
             'payout_ta': '환원액 / 평균 총자산', 'k2_n': 'KSIC2 후보 수',
             'nb_sim': '텍스트 평균 유사도', 'nb_std': '텍스트 이웃 표준편차', 'nb_mean5': '텍스트 상위 5개사 평균',
             'roa': 'ROA', 'nb_med': '텍스트 이웃 중앙값', 'nb_mean': '텍스트 이웃 평균', 'intang_int': '무형자산 취득액 / 매출',
             'cfo_ta': '영업현금흐름 / 평균 총자산', 'k3_med': 'KSIC3 중앙값',
             'nb_wmean': '텍스트 이웃 가중평균', 'k2_med': 'KSIC2 중앙값'}
    vals = pd.read_csv(res / 'peer_shap.csv', index_col=0).mean_abs_shap.nlargest(10).sort_values()
    fig, ax = plt.subplots(figsize=(3.29, 1.62))
    bars = ax.barh([names.get(x, x) if font else x for x in vals.index], vals.values, height=.62,
                   color=[orange if x.startswith('nb_') else teal if x.startswith('k') else navy for x in vals.index])
    ax.bar_label(bars, fmt='%.3f', padding=2, fontsize=6.6)
    ax.set(xlim=(0, max(.17, 1.27 * vals.max())), ylim=(-.6, 9.6))
    ax.spines[['bottom', 'left']].set_visible(False)
    ax.tick_params(length=0, pad=2)
    ax.set_xticks([])
    fig.subplots_adjust(left=.413, bottom=.02, top=.98, right=.99)
    fig.savefig(out / 'feature_importance.pdf')
    fig.savefig(out / 'feature_importance.png', dpi=220)
    plt.close(fig)
