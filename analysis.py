"""
币安合约涨幅榜数据分析
分析涨幅榜上榜币种的共性特征、衰退时间和价格表现
生成中文PDF分析报告
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, fontManager
import matplotlib.ticker as mticker
import seaborn as sns
from datetime import timedelta, datetime
import warnings
warnings.filterwarnings('ignore')

# ── 全局配置 ──────────────────────────────────────────────
# PDF 使用 TrueType 字体嵌入（解决中文乱码的关键）
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# 注册并使用 Arial Unicode MS 字体文件（可靠支持中文）
_FONT_PATH = '/Library/Fonts/Arial Unicode.ttf'
fontManager.addfont(_FONT_PATH)
_FONT_PROP = FontProperties(fname=_FONT_PATH)
_FONT_NAME = _FONT_PROP.get_name()

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [_FONT_NAME, 'Heiti TC', 'Songti SC',
                                    'PingFang HK', 'Hiragino Sans GB']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150

COLOR_PALETTE = sns.color_palette("husl", 12)
sns.set_style("whitegrid")
# seaborn 会覆盖字体设置，需要重新指定
plt.rcParams['font.sans-serif'] = [_FONT_NAME, 'Heiti TC', 'Songti SC',
                                    'PingFang HK', 'Hiragino Sans GB']

DATA_DIR = "data"
SNAPSHOT_FILE = f"{DATA_DIR}/all_snapshots_history.csv"
KLINE_FILE = f"{DATA_DIR}/contract_klines_4h.csv"
OUTPUT_PDF = "report.pdf"


# ══════════════════════════════════════════════════════════
#  数据加载与预处理
# ══════════════════════════════════════════════════════════

def load_snapshots(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], utc=True)
    df['24h%'] = pd.to_numeric(df['24h%'], errors='coerce')
    for col in ['Volume', 'Funding Rate', 'L/S Ratio', 'Avg Price 30d', 'Vol 30d', 'Weeks']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.sort_values('Timestamp', inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[快照数据] {len(df)} 条记录, {df['Symbol'].nunique()} 个币种, "
          f"时间范围: {df['Timestamp'].min().date()} ~ {df['Timestamp'].max().date()}")
    return df


def load_klines(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['Open Date'] = pd.to_datetime(df['Open Date'])
    for col in ['Open', 'High', 'Low', 'Close', 'Volume', 'Quote Asset Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.sort_values(['Symbol', 'Open Date'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[K线数据] {len(df)} 条记录, {df['Symbol'].nunique()} 个币种, "
          f"时间范围: {df['Open Date'].min().date()} ~ {df['Open Date'].max().date()}")
    return df


# ══════════════════════════════════════════════════════════
#  分析模块
# ══════════════════════════════════════════════════════════

def analyze_appearance_frequency(snap: pd.DataFrame) -> pd.DataFrame:
    """上榜频次统计"""
    freq = snap.groupby('Symbol').agg(
        上榜次数=('Timestamp', 'count'),
        首次上榜=('Timestamp', 'min'),
        末次上榜=('Timestamp', 'max'),
        平均排名=('Rank', 'mean'),
        最佳排名=('Rank', 'min'),
        平均涨幅=('24h%', 'mean'),
        最大涨幅=('24h%', 'max'),
    ).sort_values('上榜次数', ascending=False)
    freq['上榜天数'] = (freq['末次上榜'] - freq['首次上榜']).dt.total_seconds() / 86400
    return freq


def analyze_common_characteristics(snap: pd.DataFrame) -> dict:
    """上榜币种共性特征"""
    # 每个币种取首次上榜的快照（去重）
    first_appearance = snap.sort_values('Timestamp').drop_duplicates(subset='Symbol', keep='first')

    stats = {}
    for col in ['24h%', 'Volume', 'Funding Rate', 'L/S Ratio', 'Vol 30d', 'Weeks']:
        s = first_appearance[col].dropna()
        if len(s) > 0:
            stats[col] = {
                '均值': s.mean(),
                '中位数': s.median(),
                '标准差': s.std(),
                '25分位': s.quantile(0.25),
                '75分位': s.quantile(0.75),
                '最小值': s.min(),
                '最大值': s.max(),
            }
    return stats, first_appearance


def analyze_recession_time(snap: pd.DataFrame, klines: pd.DataFrame) -> pd.DataFrame:
    """衰退时间分析：首次上榜后多久跌破SMA20"""
    # 每个币种首次上榜时间
    first_entry = snap.sort_values('Timestamp').drop_duplicates('Symbol', keep='first')[
        ['Symbol', 'Timestamp', '24h%', 'Rank']
    ].rename(columns={'Timestamp': 'entry_time'})

    results = []
    for _, row in first_entry.iterrows():
        sym = row['Symbol']
        sym_klines = klines[klines['Symbol'] == sym].copy()
        if len(sym_klines) < 20:
            continue

        sym_klines = sym_klines.sort_values('Open Date').reset_index(drop=True)
        sym_klines['SMA20'] = sym_klines['Close'].rolling(window=20).mean()

        # 找到上榜后的K线
        entry_time_naive = row['entry_time'].tz_localize(None) if row['entry_time'].tzinfo else row['entry_time']
        post_entry = sym_klines[sym_klines['Open Date'] >= entry_time_naive].copy()

        if len(post_entry) < 1:
            continue

        entry_price = post_entry.iloc[0]['Close']
        peak_price = entry_price
        peak_idx = 0

        # 找峰值
        for i, krow in post_entry.iterrows():
            if krow['High'] > peak_price:
                peak_price = krow['High']
                peak_idx = i

        # 找SMA20跌破点（从上榜后开始找，需要有SMA值的行）
        post_with_sma = post_entry.dropna(subset=['SMA20'])
        recession_hours = None
        recession_drop = None

        for _, krow in post_with_sma.iterrows():
            if krow['Close'] < krow['SMA20']:
                recession_time = krow['Open Date'] - entry_time_naive
                recession_hours = recession_time.total_seconds() / 3600
                recession_drop = (krow['Close'] - peak_price) / peak_price * 100
                break

        # 计算不同时间段的收益率
        returns = {}
        for hours in [4, 8, 12, 24, 48, 72, 168]:  # 4h到7天
            target_time = entry_time_naive + timedelta(hours=hours)
            future = sym_klines[sym_klines['Open Date'] >= target_time]
            if len(future) > 0:
                future_price = future.iloc[0]['Close']
                returns[f'{hours}h_return'] = (future_price - entry_price) / entry_price * 100

        results.append({
            'Symbol': sym,
            'entry_time': row['entry_time'],
            'entry_24h_pct': row['24h%'],
            'entry_rank': row['Rank'],
            'entry_price': entry_price,
            'peak_price': peak_price,
            'peak_gain_pct': (peak_price - entry_price) / entry_price * 100,
            'recession_hours': recession_hours,
            'recession_drop_pct': recession_drop,
            **returns,
        })

    return pd.DataFrame(results)


def analyze_rank_distribution(snap: pd.DataFrame) -> pd.DataFrame:
    """排名位置分布"""
    return snap.groupby('Rank').agg(
        出现次数=('Symbol', 'count'),
        不同币种数=('Symbol', 'nunique'),
        平均涨幅=('24h%', 'mean'),
        中位涨幅=('24h%', 'median'),
    )


def analyze_time_distribution(snap: pd.DataFrame) -> dict:
    """时间分布分析"""
    snap_copy = snap.copy()
    snap_copy['hour'] = snap_copy['Timestamp'].dt.hour
    snap_copy['weekday'] = snap_copy['Timestamp'].dt.dayofweek
    snap_copy['date'] = snap_copy['Timestamp'].dt.date

    hourly = snap_copy.groupby('hour')['Symbol'].nunique()
    weekly = snap_copy.groupby('weekday')['Symbol'].nunique()
    daily_new = snap_copy.sort_values('Timestamp').drop_duplicates('Symbol', keep='first')
    daily_new_count = daily_new.groupby('date')['Symbol'].count()

    return {
        'hourly': hourly,
        'weekly': weekly,
        'daily_new': daily_new_count,
    }


def analyze_funding_ls(snap: pd.DataFrame) -> pd.DataFrame:
    """资金费率与多空比分析"""
    first = snap.sort_values('Timestamp').drop_duplicates('Symbol', keep='first')
    return first[['Symbol', 'Funding Rate', 'L/S Ratio', '24h%', 'Volume', 'Rank']].dropna()


# ══════════════════════════════════════════════════════════
#  PDF 报告生成
# ══════════════════════════════════════════════════════════

def _add_title_page(pdf: PdfPages, snap: pd.DataFrame, klines: pd.DataFrame):
    """封面页"""
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor('#1a1a2e')

    # 标题
    fig.text(0.5, 0.70, 'binance涨幅榜合约统计研究报告', fontsize=32, fontweight='bold',
             ha='center', va='center', color='#e0e0e0', fontproperties=_FONT_PROP)
    
    # 作者信息
    current_date = datetime.now().strftime('%Y-%m-%d')
    fig.text(0.5, 0.60, f'作者：Lewis Zhang', fontsize=20,
             ha='center', va='center', color='#f0c040', fontproperties=_FONT_PROP)
    fig.text(0.5, 0.55, f'日期：{current_date}', fontsize=16,
             ha='center', va='center', color='#e0e0e0', fontproperties=_FONT_PROP)
    fig.text(0.5, 0.50, f'邮箱：lewis.q.zhang@gmail.com', fontsize=16,
             ha='center', va='center', color='#a0a0a0', fontproperties=_FONT_PROP)

    info_lines = [
        f"数据时间范围: {snap['Timestamp'].min().strftime('%Y-%m-%d')} ~ {snap['Timestamp'].max().strftime('%Y-%m-%d')}",
        f"涨幅榜快照总数: {snap['Timestamp'].nunique():,} 次",
        f"涉及币种: {snap['Symbol'].nunique()} 个",
        f"K线数据: {klines['Symbol'].nunique()} 个币种 × 4小时周期",
    ]
    for i, line in enumerate(info_lines):
        fig.text(0.5, 0.35 - i * 0.05, line, fontsize=14,
                 ha='center', va='center', color='#a0a0a0', fontproperties=_FONT_PROP)

    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def _add_section_page(pdf: PdfPages, title: str, subtitle: str = ""):
    """章节分隔页"""
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor('#16213e')
    fig.text(0.5, 0.55, title, fontsize=30, fontweight='bold',
             ha='center', va='center', color='#e0e0e0', fontproperties=_FONT_PROP)
    if subtitle:
        fig.text(0.5, 0.42, subtitle, fontsize=16,
                 ha='center', va='center', color='#a0a0a0', fontproperties=_FONT_PROP)
    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_frequency(pdf: PdfPages, freq: pd.DataFrame):
    """上榜频次 Top 25"""
    top25 = freq.head(25)

    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig.suptitle('上榜频次分析 — Top 25', fontsize=18, fontweight='bold', y=0.97)

    # 左图：上榜次数
    ax = axes[0]
    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(top25)))[::-1]
    bars = ax.barh(range(len(top25)), top25['上榜次数'].values, color=colors)
    ax.set_yticks(range(len(top25)))
    ax.set_yticklabels(top25.index, fontsize=8)
    ax.set_xlabel('上榜次数')
    ax.set_title('快照中出现次数', fontsize=13)
    ax.invert_yaxis()
    for bar, val in zip(bars, top25['上榜次数'].values):
        ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
                str(int(val)), va='center', fontsize=7)

    # 右图：平均涨幅
    ax = axes[1]
    colors2 = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top25)))[::-1]
    bars2 = ax.barh(range(len(top25)), top25['平均涨幅'].values, color=colors2)
    ax.set_yticks(range(len(top25)))
    ax.set_yticklabels(top25.index, fontsize=8)
    ax.set_xlabel('平均24h涨幅 (%)')
    ax.set_title('平均涨幅', fontsize=13)
    ax.invert_yaxis()
    for bar, val in zip(bars2, top25['平均涨幅'].values):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def plot_frequency_stats(pdf: PdfPages, freq: pd.DataFrame):
    """上榜频次统计分布"""
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig.suptitle('上榜频次统计分布', fontsize=18, fontweight='bold', y=0.97)

    # 上榜次数分布
    ax = axes[0, 0]
    ax.hist(freq['上榜次数'], bins=50, color=COLOR_PALETTE[0], edgecolor='white', alpha=0.8)
    ax.set_xlabel('上榜次数')
    ax.set_ylabel('币种数量')
    ax.set_title('上榜次数分布')
    ax.axvline(freq['上榜次数'].median(), color='red', linestyle='--', label=f"中位数: {freq['上榜次数'].median():.0f}")
    ax.legend()

    # 上榜天数分布
    ax = axes[0, 1]
    ax.hist(freq['上榜天数'].dropna(), bins=40, color=COLOR_PALETTE[1], edgecolor='white', alpha=0.8)
    ax.set_xlabel('上榜持续天数')
    ax.set_ylabel('币种数量')
    ax.set_title('上榜持续天数分布')
    ax.axvline(freq['上榜天数'].median(), color='red', linestyle='--', label=f"中位数: {freq['上榜天数'].median():.1f}天")
    ax.legend()

    # 平均排名分布
    ax = axes[1, 0]
    ax.hist(freq['平均排名'], bins=20, color=COLOR_PALETTE[2], edgecolor='white', alpha=0.8)
    ax.set_xlabel('平均排名')
    ax.set_ylabel('币种数量')
    ax.set_title('平均排名分布')

    # 最大涨幅分布
    ax = axes[1, 1]
    max_gains = freq['最大涨幅'].clip(upper=freq['最大涨幅'].quantile(0.95))
    ax.hist(max_gains, bins=40, color=COLOR_PALETTE[3], edgecolor='white', alpha=0.8)
    ax.set_xlabel('最大24h涨幅 (%)')
    ax.set_ylabel('币种数量')
    ax.set_title('最大涨幅分布 (截断至95分位)')
    ax.axvline(freq['最大涨幅'].median(), color='red', linestyle='--',
               label=f"中位数: {freq['最大涨幅'].median():.1f}%")
    ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def plot_characteristics(pdf: PdfPages, stats: dict, first_df: pd.DataFrame):
    """共性特征分析"""
    fig, axes = plt.subplots(2, 3, figsize=(11.69, 8.27))
    fig.suptitle('首次上榜时的共性特征分布', fontsize=18, fontweight='bold', y=0.97)

    plot_configs = [
        ('24h%', '24小时涨幅 (%)', COLOR_PALETTE[0]),
        ('Volume', '24小时成交量', COLOR_PALETTE[1]),
        ('Funding Rate', '资金费率', COLOR_PALETTE[2]),
        ('L/S Ratio', '多空比', COLOR_PALETTE[3]),
        ('Vol 30d', '30日均成交量', COLOR_PALETTE[4]),
        ('Weeks', '上线周数', COLOR_PALETTE[5]),
    ]

    for idx, (col, label, color) in enumerate(plot_configs):
        ax = axes[idx // 3, idx % 3]
        data = first_df[col].dropna()

        if col in ['Volume', 'Vol 30d']:
            data = data[data > 0]
            if len(data) > 0:
                data = np.log10(data)
                label += ' (log10)'

        # 截断异常值到 1-99 分位
        if len(data) > 10:
            lo, hi = data.quantile(0.01), data.quantile(0.99)
            data = data[(data >= lo) & (data <= hi)]

        ax.hist(data, bins=30, color=color, edgecolor='white', alpha=0.8)
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel('币种数', fontsize=9)
        ax.axvline(data.mean(), color='red', linestyle='--', linewidth=1,
                   label=f'均值: {data.mean():.4f}')
        ax.axvline(data.median(), color='blue', linestyle=':', linewidth=1,
                   label=f'中位数: {data.median():.4f}')
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def plot_characteristics_table(pdf: PdfPages, stats: dict):
    """共性特征统计表"""
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    fig.suptitle('首次上榜共性特征统计摘要', fontsize=18, fontweight='bold', y=0.97)
    ax.axis('off')

    col_names_map = {
        '24h%': '24h涨幅(%)',
        'Volume': '成交量',
        'Funding Rate': '资金费率',
        'L/S Ratio': '多空比',
        'Vol 30d': '30日均量',
        'Weeks': '上线周数',
    }

    table_data = []
    col_labels = ['指标', '均值', '中位数', '标准差', '25%', '75%', '最小值', '最大值']
    for key, s in stats.items():
        display_name = col_names_map.get(key, key)
        row = [display_name]
        for metric in ['均值', '中位数', '标准差', '25分位', '75分位', '最小值', '最大值']:
            val = s[metric]
            if abs(val) > 1000:
                row.append(f'{val:,.0f}')
            elif abs(val) > 1:
                row.append(f'{val:.2f}')
            else:
                row.append(f'{val:.4f}')
        table_data.append(row)

    table = ax.table(cellText=table_data, colLabels=col_labels,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 2.0)

    # 为所有单元格设置中文字体
    for key, cell in table.get_celld().items():
        cell.set_text_props(fontproperties=_FONT_PROP)

    # 表头样式
    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold', fontproperties=_FONT_PROP)

    # 交替行颜色
    for i in range(len(table_data)):
        color = '#ecf0f1' if i % 2 == 0 else '#ffffff'
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(color)

    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    pdf.savefig(fig)
    plt.close(fig)


def plot_recession(pdf: PdfPages, recession: pd.DataFrame):
    """衰退时间分析"""
    valid = recession.dropna(subset=['recession_hours'])
    if len(valid) < 5:
        print("  [警告] 有效衰退数据不足，跳过衰退图表")
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig.suptitle('上榜后衰退时间分析 (跌破SMA20)', fontsize=18, fontweight='bold', y=0.97)

    # 衰退时间分布
    ax = axes[0, 0]
    hours = valid['recession_hours'].clip(upper=valid['recession_hours'].quantile(0.95))
    ax.hist(hours, bins=30, color=COLOR_PALETTE[6], edgecolor='white', alpha=0.8)
    ax.set_xlabel('衰退时间 (小时)')
    ax.set_ylabel('币种数量')
    ax.set_title('跌破SMA20所需时间分布')
    ax.axvline(hours.median(), color='red', linestyle='--',
               label=f'中位数: {hours.median():.0f}h')
    ax.axvline(hours.mean(), color='blue', linestyle=':',
               label=f'均值: {hours.mean():.0f}h')
    ax.legend()

    # 衰退时间 vs 入场涨幅
    ax = axes[0, 1]
    scatter_data = valid[valid['recession_hours'] < valid['recession_hours'].quantile(0.95)]
    ax.scatter(scatter_data['entry_24h_pct'], scatter_data['recession_hours'],
               alpha=0.5, s=20, c=COLOR_PALETTE[7])
    ax.set_xlabel('上榜时24h涨幅 (%)')
    ax.set_ylabel('衰退时间 (小时)')
    ax.set_title('入场涨幅 vs 衰退时间')

    # 衰退前峰值涨幅
    ax = axes[1, 0]
    peaks = valid['peak_gain_pct'].clip(upper=valid['peak_gain_pct'].quantile(0.95))
    ax.hist(peaks, bins=30, color=COLOR_PALETTE[8], edgecolor='white', alpha=0.8)
    ax.set_xlabel('峰值涨幅 (%)')
    ax.set_ylabel('币种数量')
    ax.set_title('上榜后到衰退前的峰值涨幅')
    ax.axvline(peaks.median(), color='red', linestyle='--',
               label=f'中位数: {peaks.median():.1f}%')
    ax.legend()

    # 按排名分组的衰退时间
    ax = axes[1, 1]
    rank_groups = valid.groupby('entry_rank')['recession_hours'].median()
    ax.bar(rank_groups.index, rank_groups.values, color=COLOR_PALETTE[9], edgecolor='white')
    ax.set_xlabel('上榜排名')
    ax.set_ylabel('中位衰退时间 (小时)')
    ax.set_title('不同排名的中位衰退时间')
    ax.set_xticks(range(1, 11))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def plot_post_entry_returns(pdf: PdfPages, recession: pd.DataFrame):
    """上榜后各时段收益率"""
    return_cols = [c for c in recession.columns if c.endswith('_return')]
    if not return_cols:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig.suptitle('上榜后各时段收益率分析', fontsize=18, fontweight='bold', y=0.97)

    # 各时段平均收益率
    ax = axes[0, 0]
    means = recession[return_cols].mean()
    medians = recession[return_cols].median()
    labels = [c.replace('_return', '') for c in return_cols]
    x = range(len(labels))
    width = 0.35
    bars1 = ax.bar([i - width/2 for i in x], means.values, width, label='均值', color=COLOR_PALETTE[0])
    bars2 = ax.bar([i + width/2 for i in x], medians.values, width, label='中位数', color=COLOR_PALETTE[1])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel('时间段')
    ax.set_ylabel('收益率 (%)')
    ax.set_title('各时段平均/中位收益率')
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.legend()

    # 各时段正收益率占比
    ax = axes[0, 1]
    positive_pct = [(recession[c] > 0).mean() * 100 for c in return_cols]
    colors = ['#2ecc71' if p > 50 else '#e74c3c' for p in positive_pct]
    bars = ax.bar(labels, positive_pct, color=colors, edgecolor='white')
    ax.axhline(50, color='gray', linestyle='--', linewidth=0.8, label='50%基线')
    ax.set_xlabel('时间段')
    ax.set_ylabel('正收益占比 (%)')
    ax.set_title('各时段正收益率占比 (胜率)')
    ax.set_ylim(0, 100)
    ax.legend()
    for bar, val in zip(bars, positive_pct):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.0f}%', ha='center', fontsize=9)

    # 24h收益率分布
    if '24h_return' in recession.columns:
        ax = axes[1, 0]
        data_24h = recession['24h_return'].dropna()
        data_24h_clip = data_24h.clip(lower=data_24h.quantile(0.02), upper=data_24h.quantile(0.98))
        ax.hist(data_24h_clip, bins=40, color=COLOR_PALETTE[4], edgecolor='white', alpha=0.8)
        ax.axvline(0, color='black', linewidth=1)
        ax.axvline(data_24h.median(), color='red', linestyle='--',
                   label=f'中位数: {data_24h.median():.1f}%')
        ax.set_xlabel('24小时收益率 (%)')
        ax.set_ylabel('币种数量')
        ax.set_title('上榜后24小时收益率分布')
        ax.legend()

    # 168h(7天)收益率分布
    if '168h_return' in recession.columns:
        ax = axes[1, 1]
        data_7d = recession['168h_return'].dropna()
        data_7d_clip = data_7d.clip(lower=data_7d.quantile(0.02), upper=data_7d.quantile(0.98))
        ax.hist(data_7d_clip, bins=40, color=COLOR_PALETTE[5], edgecolor='white', alpha=0.8)
        ax.axvline(0, color='black', linewidth=1)
        ax.axvline(data_7d.median(), color='red', linestyle='--',
                   label=f'中位数: {data_7d.median():.1f}%')
        ax.set_xlabel('7天收益率 (%)')
        ax.set_ylabel('币种数量')
        ax.set_title('上榜后7天收益率分布')
        ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def plot_rank_distribution(pdf: PdfPages, rank_dist: pd.DataFrame, snap: pd.DataFrame):
    """排名与涨幅分布"""
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig.suptitle('排名分布与涨幅特征', fontsize=18, fontweight='bold', y=0.97)

    # 各排名出现次数
    ax = axes[0, 0]
    ax.bar(rank_dist.index, rank_dist['出现次数'], color=COLOR_PALETTE[0], edgecolor='white')
    ax.set_xlabel('排名')
    ax.set_ylabel('出现次数')
    ax.set_title('各排名位置出现频次')
    ax.set_xticks(range(1, 11))

    # 各排名平均涨幅
    ax = axes[0, 1]
    ax.bar(rank_dist.index, rank_dist['平均涨幅'], color=COLOR_PALETTE[3], edgecolor='white')
    ax.set_xlabel('排名')
    ax.set_ylabel('平均24h涨幅 (%)')
    ax.set_title('各排名位置的平均涨幅')
    ax.set_xticks(range(1, 11))

    # 涨幅 boxplot by rank
    ax = axes[1, 0]
    rank_data = [snap[snap['Rank'] == r]['24h%'].dropna().values for r in range(1, 11)]
    bp = ax.boxplot(rank_data, labels=range(1, 11), patch_artist=True,
                    showfliers=False, medianprops=dict(color='red'))
    for patch, color in zip(bp['boxes'], plt.cm.viridis(np.linspace(0.2, 0.8, 10))):
        patch.set_facecolor(color)
    ax.set_xlabel('排名')
    ax.set_ylabel('24h涨幅 (%)')
    ax.set_title('各排名涨幅分布 (箱线图)')

    # 涨幅整体分布
    ax = axes[1, 1]
    gains = snap['24h%'].dropna()
    gains_clip = gains.clip(upper=gains.quantile(0.95))
    ax.hist(gains_clip, bins=50, color=COLOR_PALETTE[2], edgecolor='white', alpha=0.8)
    ax.set_xlabel('24h涨幅 (%)')
    ax.set_ylabel('频次')
    ax.set_title('所有上榜记录的涨幅分布')
    ax.axvline(gains.median(), color='red', linestyle='--',
               label=f'中位数: {gains.median():.1f}%')
    ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def plot_time_distribution(pdf: PdfPages, time_dist: dict):
    """时间分布"""
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig.suptitle('上榜时间分布特征', fontsize=18, fontweight='bold', y=0.97)

    # 每小时分布
    ax = axes[0, 0]
    hourly = time_dist['hourly'].reindex(range(24), fill_value=0)
    ax.bar(hourly.index, hourly.values, color=COLOR_PALETTE[0], edgecolor='white')
    ax.set_xlabel('小时 (UTC)')
    ax.set_ylabel('不同币种数')
    ax.set_title('不同小时上榜的币种数')
    ax.set_xticks(range(0, 24, 2))

    # 每天新增币种数
    ax = axes[0, 1]
    daily = time_dist['daily_new']
    ax.plot(range(len(daily)), daily.values, color=COLOR_PALETTE[1], marker='o', markersize=3)
    ax.set_ylabel('新增上榜币种数')
    ax.set_title('每日新增上榜币种趋势')
    # 稀疏 x 轴标签
    step = max(1, len(daily) // 10)
    tick_idx = list(range(0, len(daily), step))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([str(daily.index[i]) for i in tick_idx], rotation=45, fontsize=7)

    # 星期分布
    ax = axes[1, 0]
    weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    weekly = time_dist['weekly'].reindex(range(7), fill_value=0)
    ax.bar(range(7), weekly.values, color=COLOR_PALETTE[2], edgecolor='white')
    ax.set_xticks(range(7))
    ax.set_xticklabels(weekday_names)
    ax.set_ylabel('不同币种数')
    ax.set_title('星期分布')

    # 每日上榜总次数趋势
    ax = axes[1, 1]
    ax.text(0.5, 0.5, f"数据覆盖 {len(daily)} 天\n"
            f"日均新上榜 {daily.mean():.1f} 个币种\n"
            f"最多单日 {daily.max()} 个\n"
            f"最少单日 {daily.min()} 个",
            transform=ax.transAxes, fontsize=14, ha='center', va='center',
            fontproperties=_FONT_PROP,
            bbox=dict(boxstyle='round,pad=0.8', facecolor='#ecf0f1'))
    ax.set_title('每日新增统计摘要')
    ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def plot_funding_ls(pdf: PdfPages, fl_df: pd.DataFrame):
    """资金费率与多空比分析"""
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig.suptitle('资金费率与多空比分析', fontsize=18, fontweight='bold', y=0.97)

    # 资金费率分布
    ax = axes[0, 0]
    fr = fl_df['Funding Rate'].dropna()
    fr_clip = fr.clip(lower=fr.quantile(0.02), upper=fr.quantile(0.98))
    ax.hist(fr_clip, bins=40, color=COLOR_PALETTE[6], edgecolor='white', alpha=0.8)
    ax.axvline(0, color='black', linewidth=1)
    ax.axvline(fr.median(), color='red', linestyle='--',
               label=f'中位数: {fr.median():.4f}')
    ax.set_xlabel('资金费率')
    ax.set_ylabel('币种数')
    ax.set_title('首次上榜时资金费率分布')
    ax.legend()

    # 多空比分布
    ax = axes[0, 1]
    ls = fl_df['L/S Ratio'].dropna()
    ls_clip = ls.clip(lower=ls.quantile(0.02), upper=ls.quantile(0.98))
    ax.hist(ls_clip, bins=40, color=COLOR_PALETTE[7], edgecolor='white', alpha=0.8)
    ax.axvline(1.0, color='black', linewidth=1, label='多空平衡线')
    ax.axvline(ls.median(), color='red', linestyle='--',
               label=f'中位数: {ls.median():.2f}')
    ax.set_xlabel('多空比 (L/S Ratio)')
    ax.set_ylabel('币种数')
    ax.set_title('首次上榜时多空比分布')
    ax.legend()

    # 资金费率 vs 涨幅
    ax = axes[1, 0]
    ax.scatter(fl_df['Funding Rate'], fl_df['24h%'], alpha=0.4, s=15, c=COLOR_PALETTE[8])
    ax.set_xlabel('资金费率')
    ax.set_ylabel('24h涨幅 (%)')
    ax.set_title('资金费率 vs 涨幅')

    # 多空比 vs 涨幅
    ax = axes[1, 1]
    ax.scatter(fl_df['L/S Ratio'], fl_df['24h%'], alpha=0.4, s=15, c=COLOR_PALETTE[9])
    ax.set_xlabel('多空比')
    ax.set_ylabel('24h涨幅 (%)')
    ax.set_title('多空比 vs 涨幅')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def plot_returns_table(pdf: PdfPages, recession: pd.DataFrame):
    """收益率统计表"""
    return_cols = [c for c in recession.columns if c.endswith('_return')]
    if not return_cols:
        return

    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    fig.suptitle('上榜后各时段收益率统计摘要', fontsize=18, fontweight='bold', y=0.97)
    ax.axis('off')

    col_labels = ['时间段', '样本数', '均值(%)', '中位数(%)', '标准差(%)',
                  '正收益占比', '最大收益(%)', '最大亏损(%)']
    table_data = []
    for c in return_cols:
        s = recession[c].dropna()
        if len(s) == 0:
            continue
        label = c.replace('_return', '')
        pos_pct = (s > 0).mean() * 100
        table_data.append([
            label, f'{len(s)}',
            f'{s.mean():.2f}', f'{s.median():.2f}', f'{s.std():.2f}',
            f'{pos_pct:.0f}%', f'{s.max():.1f}', f'{s.min():.1f}',
        ])

    # 衰退时间汇总
    valid_rec = recession['recession_hours'].dropna()
    if len(valid_rec) > 0:
        table_data.append([
            'SMA20衰退', f'{len(valid_rec)}',
            f'{valid_rec.mean():.0f}h', f'{valid_rec.median():.0f}h', f'{valid_rec.std():.0f}h',
            f'{(len(valid_rec)/len(recession))*100:.0f}%触发', '-', '-',
        ])

    table = ax.table(cellText=table_data, colLabels=col_labels,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 2.2)

    # 为所有单元格设置中文字体
    for key, cell in table.get_celld().items():
        cell.set_text_props(fontproperties=_FONT_PROP)

    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold', fontproperties=_FONT_PROP)
    for i in range(len(table_data)):
        color = '#ecf0f1' if i % 2 == 0 else '#ffffff'
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(color)

    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    pdf.savefig(fig)
    plt.close(fig)


def plot_conclusion(pdf: PdfPages, freq: pd.DataFrame, recession: pd.DataFrame,
                    stats: dict, snap: pd.DataFrame, rank_dist: pd.DataFrame, time_dist: dict):
    """结论总结页"""
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor('#f8f9fa')
    fig.suptitle('核心发现与结论', fontsize=22, fontweight='bold', y=0.95, fontproperties=_FONT_PROP)

    lines = []
    lines.append("━" * 65)
    
    # 1. 频次与头部效应
    lines.append("【一、市场集中度与频次】")
    lines.append(f"  • 本次统计共覆盖 {snap['Symbol'].nunique()} 个币种的 {snap['Timestamp'].nunique()} 次快照。")
    top5_share = freq.head(5)['上榜次数'].sum() / freq['上榜次数'].sum() * 100
    lines.append(f"  • 头部效应显著：前5名热门币种占据了总上榜次数的 {top5_share:.1f}%。")
    lines.append(f"  • 币种平均上榜 {freq['上榜次数'].mean():.1f} 次，中位数 {freq['上榜次数'].median():.0f} 次。")
    lines.append("  • 这表明少数“妖币”反复活跃，而大多数币种仅是昙花一现。")
    lines.append("")

    # 2. 特征画像
    lines.append("【二、上榜币种特征画像】")
    if '24h%' in stats:
        lines.append(f"  • 涨幅门槛：上榜币种的24h涨幅均值为 {stats['24h%']['均值']:.1f}%，中位数为 {stats['24h%']['中位数']:.1f}%。")
    
    if 'Funding Rate' in stats and 'L/S Ratio' in stats:
        fr_median = stats['Funding Rate']['中位数']
        ls_median = stats['L/S Ratio']['中位数']
        ls_desc = "偏多" if ls_median > 1 else "偏空"
        fr_desc = "正费率（做多成本高）" if fr_median > 0 else "负费率（空头支付多头）"
        lines.append(f"  • 资金博弈：平均资金费率为 {fr_median:.4f} ({fr_desc})，多空比为 {ls_median:.2f} ({ls_desc})。")
        lines.append("  • 这暗示了主力资金在拉升过程中的持仓倾向与市场情绪。")
    lines.append("")

    # 3. 衰退与风险
    lines.append("【三、行情持续性与衰退风险】")
    valid_rec = recession.dropna(subset=['recession_hours'])
    if len(valid_rec) > 5:
        crash_rate = len(valid_rec)/len(recession)*100
        median_crash_time = valid_rec['recession_hours'].median()
        lines.append(f"  • 极高回调风险：{crash_rate:.0f}% 的上榜币种最终会跌破SMA20均线。")
        lines.append(f"  • 黄金窗口期：跌破均线的中位时间仅为 {median_crash_time:.0f} 小时 (约 {median_crash_time/24:.1f} 天)。")
        lines.append(f"  • 见顶特征：在衰退前，币种通常还能录得 {valid_rec['peak_gain_pct'].median():.1f}% 的额外峰值涨幅。")
    else:
        lines.append("  • 目前有效衰退样本不足，无法准确评估风险周期。")
    lines.append("")

    # 4. 收益率与择时
    lines.append("【四、持仓收益率表现】")
    best_window = "未知"
    best_return = -999
    
    time_windows = [(24, '24小时'), (72, '3天'), (168, '7天')]
    return_summary = []
    
    for hours, label in time_windows:
        col = f'{hours}h_return'
        if col in recession.columns:
            s = recession[col].dropna()
            if len(s) > 0:
                med_ret = s.median()
                pos_rate = (s > 0).mean() * 100
                return_summary.append(f"{label}中位收益 {med_ret:.1f}% (胜率{pos_rate:.0f}%)")
                if med_ret > best_return:
                    best_return = med_ret
                    best_window = label

    lines.append(f"  • 收益概览：{', '.join(return_summary)}。")
    lines.append(f"  • 择时建议：数据显示持有 {best_window} 的收益/胜率相对较优，随后收益率普遍呈现下降趋势。")
    lines.append("  • 长期持有上榜币种通常面临较大的负收益风险。")
    lines.append("")
    
    # 5. 时间与排名规律
    lines.append("【五、时间与排名规律】")
    top_rank_gain = rank_dist.loc[1, '平均涨幅'] if 1 in rank_dist.index else 0
    avg_rank_gain = rank_dist['平均涨幅'].mean()
    lines.append(f"  • 龙头效应：排名第1的币种平均涨幅达 {top_rank_gain:.1f}%，显著高于整体平均水平 ({avg_rank_gain:.1f}%)。")
    
    hourly_counts = time_dist['hourly']
    peak_hour = hourly_counts.idxmax()
    lines.append(f"  • 活跃时段：UTC时间 {peak_hour} 点是上榜币种出现的高峰期，建议重点关注该时段。")

    lines.append("━" * 65)

    text = "\n".join(lines)
    # 调整字体大小和位置以适应更多内容
    fig.text(0.08, 0.50, text, fontsize=10, fontproperties=_FONT_PROP,
             va='center', ha='left',
             bbox=dict(boxstyle='round,pad=1.0', facecolor='white', edgecolor='#bdc3c7'))

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    pdf.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)


# ══════════════════════════════════════════════════════════
#  主函数
# ══════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  币安合约涨幅榜数据分析")
    print("=" * 60)

    # 加载数据
    print("\n[1/7] 加载数据...")
    snap = load_snapshots(SNAPSHOT_FILE)
    klines = load_klines(KLINE_FILE)

    # 分析
    print("\n[2/7] 上榜频次分析...")
    freq = analyze_appearance_frequency(snap)
    print(f"  Top 5: {list(freq.head(5).index)}")

    print("\n[3/7] 共性特征分析...")
    stats, first_df = analyze_common_characteristics(snap)

    print("\n[4/7] 衰退时间分析 (这可能需要一些时间)...")
    recession = analyze_recession_time(snap, klines)
    valid_rec = recession.dropna(subset=['recession_hours'])
    print(f"  分析了 {len(recession)} 个币种, {len(valid_rec)} 个触发衰退信号")
    if len(valid_rec) > 0:
        print(f"  中位衰退时间: {valid_rec['recession_hours'].median():.0f} 小时")

    print("\n[5/7] 排名分布分析...")
    rank_dist = analyze_rank_distribution(snap)

    print("\n[6/7] 时间分布分析...")
    time_dist = analyze_time_distribution(snap)

    print("\n[7/7] 资金费率与多空比分析...")
    fl_df = analyze_funding_ls(snap)

    # 生成 PDF 报告
    print("\n" + "=" * 60)
    print("  生成 PDF 报告...")
    print("=" * 60)

    with PdfPages(OUTPUT_PDF) as pdf:
        _add_title_page(pdf, snap, klines)
        
        print("  > 上榜频次分析")
        plot_frequency(pdf, freq)
        plot_frequency_stats(pdf, freq)

        print("  > 共性特征分析")
        plot_characteristics(pdf, stats, first_df)
        plot_characteristics_table(pdf, stats)

        print("  > 衰退时间分析")
        plot_recession(pdf, recession)

        print("  > 上榜后收益分析")
        plot_post_entry_returns(pdf, recession)
        plot_returns_table(pdf, recession)

        print("  > 排名与涨幅分布")
        plot_rank_distribution(pdf, rank_dist, snap)

        print("  > 时间分布")
        plot_time_distribution(pdf, time_dist)

        print("  > 资金费率与多空比")
        plot_funding_ls(pdf, fl_df)

        print("  > 核心结论")
        plot_conclusion(pdf, freq, recession, stats, snap, rank_dist, time_dist)

    print(f"\n报告已生成: {OUTPUT_PDF}")


if __name__ == '__main__':
    main()
