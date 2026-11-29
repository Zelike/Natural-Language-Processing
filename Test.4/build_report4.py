# -*- coding: utf-8 -*-
import subprocess
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

TEMPLATE = Path(r"C:\Users\jwz07\Desktop\NLP实验报告\学号-姓名-自然语言处理实验报告模板.docx")
OUT = Path(r"C:\Users\jwz07\Desktop\NLP实验报告\NLP实验4_神经语言模型_2429020009_荆文泽_自然语言处理实验报告.docx")
T4 = Path(r"D:\NLP\Test.4")
SOFFICE = r"C:\Users\jwz07\.zcode\preinstalled-tools\production\bin\zcode-soffice.EXE"
PDFTOTEXT = r"C:\Users\jwz07\.zcode\preinstalled-tools\production\bin\pdftotext.EXE"

TOC_KEYS = [
    "第四次实验：神经语言模型的构建与中文短句续写",
    "一、实验目的",
    "二、实验准备",
    "三、实验内容",
    "1. 实验环境说明",
    "2. 实验步骤、代码与运行结果",
    "3. 提高任务（选做）",
    "四、实验心得",
    "1. 思考题解答",
    "2. 实验心得体会",
]


def style_run(r, bold=False, size=12.0, east="宋体", ascii_font="Times New Roman"):
    r.font.name = ascii_font
    r.font.size = Pt(size)
    r.font.bold = bold
    rPr = r._element.get_or_add_rPr()
    rf = rPr.get_or_add_rFonts()
    rf.set(qn("w:eastAsia"), east)


def para(doc, text, bold=False, size=12.0, indent=False, align=None, ls=1.25,
         east="宋体", before=0, after=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = ls
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    style_run(r, bold=bold, size=size, east=east)
    return p


def code_para(doc, lines):
    # 逐行独立段落，避免软回车（w:br）在显示编辑标记时暴露为向下箭头
    for i, line in enumerate(lines):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = 1.05
        pf.space_before = Pt(4) if i == 0 else Pt(0)
        pf.space_after = Pt(4) if i == len(lines) - 1 else Pt(0)
        r = p.add_run(line)
        style_run(r, size=10.5, ascii_font="Consolas")


def h1(doc, text):
    para(doc, text, bold=True, size=14.0, east="黑体", before=16, after=8)


def h2(doc, text):
    para(doc, text, bold=True, size=12.0, east="黑体", before=12, after=6)


def h3(doc, text):
    para(doc, text, bold=True, size=12.0, east="黑体", before=10, after=4)


def add_table(doc, headers, rows, col_widths=None):
    tb = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    try:
        tb.style = "Table Grid"
    except KeyError:
        from docx.oxml import OxmlElement
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            borders.append(el)
        tb._tbl.tblPr.append(borders)
    tb.alignment = 1
    for j, h in enumerate(headers):
        c = tb.rows[0].cells[j]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        style_run(r, bold=True, size=10.5)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            c = tb.rows[i].cells[j]
            c.text = ""
            r = c.paragraphs[0].add_run(str(v))
            style_run(r, size=10.5)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if col_widths:
        for j, w in enumerate(col_widths):
            for row in tb.rows:
                row.cells[j].width = Cm(w)
    return tb


def table_caption(doc, text):
    para(doc, text, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, ls=1.0, before=4, after=12)


def add_figure(doc, path, caption, width_cm=15.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = para(doc, caption, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, ls=1.0, after=12)


def fill_cover(doc):
    fields = {
        8: [(2, "        荆文泽")],
        9: [(2, "       2429020009")],
        10: [(1, " 人工智能(智慧城市建设与智慧社会治理院士卓越班)")],
        11: [(1, "       智城2401")],
        12: [(1, "       陈姣龙")],
        13: [(1, "      2026  年   "), (2, "11 "), (3, "月   28 日          ")],
    }
    for idx, edits in fields.items():
        p = doc.paragraphs[idx]
        for run_i, text in edits:
            p.runs[run_i].text = text


def replace_toc(doc, pages):
    ps = doc.paragraphs
    toc_start = next(i for i, p in enumerate(ps) if p.text.strip().startswith("目"))
    sect = next(i for i, p in enumerate(ps)
                if p._p.find(qn("w:pPr")) is not None
                and p._p.find(qn("w:pPr")).find(qn("w:sectPr")) is not None)
    for p in ps[toc_start + 1:sect]:
        p._p.getparent().remove(p._p)
    ps = doc.paragraphs
    sect_p = ps[next(i for i, p in enumerate(ps)
                     if p._p.find(qn("w:pPr")) is not None
                     and p._p.find(qn("w:pPr")).find(qn("w:sectPr")) is not None)]
    for key in TOC_KEYS:
        new_p = doc.add_paragraph(style="toc 1")
        sect_p._p.addprevious(new_p._p)
        new_p.paragraph_format.line_spacing = 1.25
        new_p.paragraph_format.space_after = Pt(4)
        new_p.paragraph_format.tab_stops.add_tab_stop(Cm(15.2), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        num = (pages or {}).get(key, 1)
        r = new_p.add_run(f"{key}\t{num}")
        style_run(r, size=12.0)


def build_body(doc):
    ps = doc.paragraphs
    sect = next(i for i, p in enumerate(ps)
                if p._p.find(qn("w:pPr")) is not None
                and p._p.find(qn("w:pPr")).find(qn("w:sectPr")) is not None)
    sect_el = ps[sect]._p
    for p in ps[sect + 1:]:
        p._p.getparent().remove(p._p)
    body = doc.element.body
    seen = False
    for child in list(body):
        if child is sect_el:
            seen = True
            continue
        if seen and child.tag not in (qn("w:p"), qn("w:sectPr")):
            body.remove(child)

    para(doc, TOC_KEYS[0], bold=True, size=16.0, east="黑体", after=10)

    h1(doc, "一、实验目的")
    for t in [
        "（1）区分“学习词向量”和“学习给定前文后的下一词概率分布”这两种建模目标。",
        "（2）掌握固定窗口（FFNN）和序列形式（RNN）两类语言模型训练样本的构造方法，能正确处理句首、句末和未登录词。",
        "（3）会用词嵌入、隐藏层和输出层搭建前馈神经语言模型，会用单层单向 RNN 搭建序列语言模型，理解隐藏状态与时间步之间的参数共享。",
        "（4）能使用交叉熵、反向传播和优化器完成训练，按全语料有效词元加权计算 NLL 和 PPL，保证评价口径一致、不引入数据泄漏。",
        "（5）实现下一词 Top-5 推荐、贪心续写和温度采样，比较不同解码策略对生成结果的影响。",
        "（6）完成统计基线对照、变长小批量、截断 BPTT 等提高任务，解释小语料、未登录词、过拟合对模型结果的影响。",
    ]:
        para(doc, t, indent=True, after=2)

    h1(doc, "二、实验准备")
    para(doc, "本次实验在实验3统计语言模型的基础上改用神经网络建模，需要处理双词表、窗口与序列两种样本形式、词嵌入的联合训练、交叉熵损失以及按词元加权的评估等问题。", indent=True, after=2)
    h3(doc, "（1）实验数据集介绍")
    para(doc, "• 任务一教学语料：6 条中文切分句子（如“学校 今天 发布 通知”），共 10 种普通词。这部分只用来理解原理和调试程序，不参与正式训练。", indent=False, after=2)
    para(doc, "• 任务二正式语料：沿用实验3的数据。训练集 72 句校园新闻和工作通告，总词次 358，普通词 141 种；验证集和测试集各 12 道缺词补全题，把参考答案的选项填进空位后得到 12 句评价文本，分别有 74 和 75 个有效预测目标（每句一个句末事件）。检查过 dev 和 test 的参考句，没有词表外的词。", indent=False, after=2)
    h3(doc, "（2）实验所采用的模型/算法")
    para(doc, "• FFNN-LM：Embedding 查表后把前 m 个词向量按顺序拼接，接一层 Linear+Tanh 隐藏层，最后 Linear 输出 143 维 logits。基础配置 m=2、d=32、H=64，另设 m=1 作单因素对照，提高任务里还实现了带输入-输出直接连接的变体。", indent=False, after=2)
    para(doc, "• RNN-LM：Embedding 接单层单向 Tanh RNN（batch_first=True），再接 Linear 输出层，d=32、H=64。输入是 <s> 加句词，目标是句词加 </s>，每句开始时隐藏状态置零。", indent=False, after=2)
    para(doc, "• 统计基线（提高任务）：直接 import 实验3写好的 NgramLanguageModel（Bigram+加K），K 只根据验证集选择。", indent=False, after=2)
    para(doc, "• 解码算法：贪心（每步取概率最大的词）和温度采样（q_T = softmax(z/T)，T 取 0.7、1.0、1.3，种子 7/17/27）。停止条件是生成 </s>，或者新增词数达到 15（记为 max_length）。", indent=False, after=2)
    h3(doc, "（3）实验所采用的性能评估指标")
    para(doc, "• 词元加权 NLL/PPL：先把全部有效词元的负对数概率加起来，再除以总词元数（训练 430、验证 74、测试 75），不做“句均之后再平均”。评分用 log_softmax，在完整 143 维预测词表上计算。", indent=False, after=2)
    para(doc, "• 验证选型与早停：每轮结束后在评价模式下计算训练集和验证集的 NLL。早停规则是验证 NLL 比参考值下降不足 1e-4 且连续 10 轮就停止，最多 100 轮；最终在 1e-4 容差内以验证 NLL 为主，相同则取参数更少的，再相同取轮次更早的。", indent=False, after=2)
    para(doc, "• 生成与诊断指标：Top-5 的原始概率和完整分布概率和；停止原因区分 eos 和 max_length；填充前后逐词 logP 的等价性；裁剪前的梯度范数；缺词补全的答对数和并列题数。", indent=False, after=2)

    h1(doc, "三、实验内容")
    h2(doc, "1. 实验环境说明")
    for t in [
        "• 操作系统：Windows 11 (64位)；处理器硬件：AMD 平台（CPU 训练）。",
        "• 解释器与环境：Miniconda3 虚拟环境 nlp（Python 3.10.21）。",
        "• 核心依赖：PyTorch 2.14.0+cpu、Matplotlib 3.10.9。",
        "• 开发工具：Visual Studio Code。代码组织为共享核心模块 neural_lm_core.py（词表、样本构造、两个模型、评估与生成），加 task.1、task.2 两个任务目录，最后由 build_nb4.py 汇总生成可复现的 Notebook。",
        "• 随机种子：任务二训练与初始化 42（任务一 RNN 用 123），温度采样 7/17/27。",
    ]:
        para(doc, t, indent=False, after=2)

    h2(doc, "2. 实验步骤、代码与运行结果")
    h3(doc, "【步骤 1：双词表建立与预测样本构造】")
    para(doc, "为了让句首和填充标记不会被当成要预测的词，实验把词表分成三套：普通词表只由训练文本建立；预测词表在普通词基础上加 </s> 和 <unk>；输入词表再加一个 <s>。两套编号相互独立，同一个编号在两张表里不一定是同一个词。核心实现如下：", indent=True, after=2)
    code_para(doc, [
        "def build_vocabs(train_sents):",
        "    words = []",
        "    for sent in train_sents:",
        "        for w in sent:",
        "            if w not in words:",
        "                words.append(w)",
        "    v_out = {w: i for i, w in enumerate(words + [EOS, UNK])}",
        "    v_in = {w: i for i, w in enumerate([SOS] + words + [EOS, UNK])}",
        "    return v_out, v_in",
        "",
        "def ffnn_windows(sent, m):  # 句首补 m 个 <s>，每句 L+1 个预测位置",
        "    seq = [SOS] * m + sent + [EOS]",
        "    return [(seq[i - m:i], seq[i]) for i in range(m, len(seq))]",
    ])
    para(doc, "【运行结果】运行后确认：任务一普通词表 10 项、预测词表 12 项、输入词表 13 项；6 句每句贡献 L+1=5 个预测位置，共 30 条窗口样本，输入张量形状 [30,2]、目标 [30]，目标里没有 <s>。把窗口改成 m=1 和 m=3，输入形状相应变成 [30,1] 和 [30,3]，目标数不变。", indent=True, after=2)
    add_figure(doc, T4 / "shots" / "task1_terminal_1.png", "图 1  任务一（task1.py）终端运行与实验结果截图（一）", 15.0)
    para(doc, "从图 1 可以看到三套词表的规模、窗口样本的具体样子（比如“<s> <s> → 学校 (id 0)”、“发布 通知 → </s> (id 10)”），以及三种窗口下的输入形状，都和设计约定一致，边界检查通过。", indent=True, after=2)

    h3(doc, "【步骤 2：FFNN-LM 搭建、训练与嵌入联合更新】")
    para(doc, "模型结构是 Embedding 查表，把前 m 个词向量按词序拼接（不取平均，保留顺序信息），接一层 Linear+Tanh 隐藏层，再接 Linear 输出 logits。输出层大小等于预测词表的 12，不包含只在输入侧用的 <s>。训练时交叉熵直接接收 logits，优化器 Adam、学习率 0.01，30 个样本一次全部前向，训练 100 轮：", indent=True, after=2)
    code_para(doc, [
        "class FFNNLM(nn.Module):",
        "    def __init__(self, n_in, n_out, m, d, hidden):",
        "        super().__init__()",
        "        self.m = m",
        "        self.emb = nn.Embedding(n_in, d)",
        "        self.hidden = nn.Linear(m * d, hidden)",
        "        self.output = nn.Linear(hidden, n_out)",
        "    def forward(self, ctx):  # ctx [B, m]",
        "        h = torch.tanh(self.hidden(self.emb(ctx).flatten(1)))",
        "        return self.output(h)",
        "",
        "for epoch in range(100):  # 30 个样本一次前向",
        "    opt.zero_grad()",
        "    loss = F.cross_entropy(ffnn(X[2]), Y[2])",
        "    loss.backward(); opt.step()",
    ])
    add_figure(doc, T4 / "task.1" / "ffnn_toy_loss.png", "图 2  任务一 FFNN 训练损失曲线（m=2, d=16, H=32）", 12.0)
    para(doc, "【运行结果】损失从 2.5267 降到 0.4534，全程没有出现 NaN，输出分布的概率和始终是 1.000000。对比“学校”这个词的输入嵌入，训练前后最大变化 0.446124，说明词嵌入确实跟着下一词预测任务一起更新了。训练前两个查询前缀的 Top-5 都是 0.09 到 0.12 之间的均匀噪声，没有任何语言学含义；训练后“学校 今天”的 Top-1 变成“发布”（p=0.9988），“学生 今天”的 Top-1 变成“提交”（p=0.9961）。逐词评分方面，训练句“学校 今天 发布 通知”的 PPL 是 1.6469，而新组合“学校 今天 提交 报告”的 PPL 是 8.6817。新组合也有非零概率，这只能说明嵌入空间里的词向量可以组合，并不能说明模型“理解”了这个句子。", indent=True, after=2)
    add_figure(doc, T4 / "shots" / "task1_terminal_2.png", "图 3  任务一（task1.py）终端运行与实验结果截图（二）", 15.0)
    para(doc, "从图 3 可以看到训练前后同一前缀的 Top-5 变化非常明显，逐词评分把每个预测位置（包括句末）的对数概率都列了出来，数值和正文一致。", indent=True, after=2)

    h3(doc, "【步骤 3：RNN-LM 搭建与隐状态检查】")
    para(doc, "RNN 的输入和目标错开一位：X 是 <s> 加句词，Y 是句词加 </s>，同样是 30 个有效目标。为验证隐藏状态的传递机制，在评价模式下比较“整句一次输入”和“逐词输入、传递隐藏状态”两种方式的逐步 logits：", indent=True, after=2)
    code_para(doc, [
        "with torch.no_grad():  # 整句一次输入",
        "    full, _ = rnn(xi)",
        "h = torch.zeros(1, 1, 32)  # 逐词传递隐藏状态",
        "for wid in xi[0]:",
        "    out, h = rnn.rnn(rnn.emb(wid.view(1, 1)), h)",
        "    parts.append(rnn.output(out[0, 0]))",
    ])
    para(doc, "【运行结果】两种方式的逐步 logits 最大差 1.04e-07，在浮点容差内完全等价，说明 batch_first=True 不影响 h_n 的轴序，隐藏状态确实在时间步之间传递。分别读入“学校 今天”和“学生 今天”之后，隐藏状态差 0.174、输出分布差 0.473：状态不同不一定导致排名不同，但机制上确实区分了两个前缀。训练 100 轮后句损失和从 15.10 降到 2.22，反向传播链路正常。", indent=True, after=2)

    h3(doc, "【步骤 4：任务二数据核验与两模型训练选模】")
    para(doc, "正式训练前重新初始化模型，不沿用任务一的参数。统一协议：种子 42，Adam 学习率 0.01，损失取句内平均交叉熵，梯度范数上限 1.0，每轮结束后在评价模式下按全语料词元加权计算训练集和验证集的 NLL。早停规则是验证 NLL 比参考值下降不足 1e-4 且连续 10 轮就停，最多 100 轮。单因素对照选的是 FFNN 的 m=1 和 m=2。模型比较和固定测试结果见表 1，训练曲线见图 4。", indent=True, after=2)
    add_table(doc, ["模型/对照", "m/d/H", "参数量", "最佳轮次", "训练NLL", "验证NLL", "验证PPL", "测试NLL", "测试PPL"], [
        ["FFNN基础版", "2/32/64", 18063, 3, 1.4067, 2.5150, 12.37, 2.1309, 8.42],
        ["RNN基础版", "—/32/64", 20175, 4, 1.7411, 2.3392, 10.37, 2.2464, 9.45],
        ["FFNN对照", "1/32/64", 16015, 15, 1.6199, 2.3049, 10.02, 1.9365, 6.93],
    ])
    table_caption(doc, "表 1  模型比较与固定测试结果（验证选型：RNN_h64，容差 1e-4 内参数少者优先）")
    add_figure(doc, T4 / "task.2" / "results" / "training_curves.png", "图 4  三个模型的训练/验证 NLL 曲线（轮末全语料评估）", 16.0)
    para(doc, "【运行结果】三个模型的曲线都出现了训练 NLL 下降、验证 NLL 先降后升的过拟合分离：FFNN_m2 的最佳轮次只有第 3 轮，RNN 是第 4 轮，FFNN_m1 是第 15 轮，三者分别在第 13、14、25 轮触发早停。比较意外的是 m=1 对照在验证集（2.3049）和测试集（PPL 6.93）上都比 m=2 基础版和 RNN 好，原因应该是 72 句的小语料撑不起更宽窗口带来的额外参数，过拟合反而更快。最终按验证 NLL 选了 RNN_h64，但它在测试集上（PPL 9.45）只排第三。这说明验证集选出的模型并不一定是测试集上最好的，12 句的测试集也支撑不起“哪种架构更强”这类结论。", indent=True, after=2)

    h3(doc, "【步骤 5：下一词 Top-5 推荐】")
    para(doc, "从 checkpoints 重新加载最佳参数。FFNN 只保留最近 m 个词，不够就在左边补 <s>；RNN 从零状态开始依次读入 <s> 和全部前缀，同一次查询只读一遍。六个指定前缀的 Top-3 见表 2（完整 143 维词表上的原始概率）。", indent=True, after=2)
    add_table(doc, ["前缀", "FFNN_m2 Top-3", "RNN_h64 Top-3"], [
        ["P01 工作人员 正在", "降低(.32) 排查(.20) 预测(.17)", "排查(.26) 提交(.12) 降低(.12)"],
        ["P02 技术人员 正在", "排查(.38) 降低(.20) 扩大(.11)", "排查(.35) 安装(.15) 提交(.10)"],
        ["P03 研究人员 正在", "预测(.72) 计算(.14) 降低(.02)", "排查(.21) 预测(.20) 提交(.12)"],
        ["P04 学生 今天", "排查(.37) 提交(.32) 召开(.11)", "召开(.25) 排查(.23) 保护(.16)"],
        ["P05 学校 计划", "扩大(.71) </s>(.09) 召开(.05)", "扩大(.16) 保护(.12) 明天(.08)"],
        ["P06 平台 需要", "降低(.65) 扩大(.17) 预测(.04)", "扩大(.20) 降低(.10) 保护(.10)"],
    ])
    table_caption(doc, "表 2  六个指定前缀的下一词 Top-3 推荐（完整分布概率和均为 1.000000）")
    para(doc, "【运行结果】P01 到 P06 的前缀词都在词表里，没有 OOV。P05 的 FFNN Top-5 里出现了 </s>（原始概率 0.0868），按要求直接标出来，没有删除或重新归一化。另外，同一前缀本来就有多个合理的下一词，比如 P01 的降低、排查、预测都说得通，所以这六个人工查询不算“唯一正确词准确率”。", indent=True, after=2)

    h3(doc, "【步骤 6：短句续写与解码对照】")
    para(doc, "对 P01–P06 各用两个模型生成一条贪心续写，共 12 条全部保留；再用选定的 RNN_h64 对固定前缀“研究人员 正在”做温度采样，T 取 0.7、1.0、1.3，种子取 7、17、27，共 9 条，结果见表 3 和表 4。", indent=True, after=2)
    add_table(doc, ["前缀", "模型", "贪心续写", "新增词数", "停止原因"], [
        ["P01", "FFNN", "降低环境噪声", 3, "eos"], ["P01", "RNN", "排查设备故障", 3, "eos"],
        ["P02", "FFNN", "排查设备错误", 3, "eos"], ["P02", "RNN", "排查设备故障", 3, "eos"],
        ["P03", "FFNN", "预测天气变化", 3, "eos"], ["P03", "RNN", "排查设备故障", 3, "eos"],
        ["P04", "FFNN", "排查设备错误", 3, "eos"], ["P04", "RNN", "召开新闻发布会", 3, "eos"],
        ["P05", "FFNN", "扩大招生规模", 3, "eos"], ["P05", "RNN", "扩大招生公告", 3, "eos"],
        ["P06", "FFNN", "降低设备成本", 3, "eos"], ["P06", "RNN", "扩大实验规模", 3, "eos"],
    ])
    table_caption(doc, "表 3  六前缀两模型贪心续写（12 条全部保留）")
    add_table(doc, ["温度", "种子", "采样文本", "新增词数", "停止原因"], [
        [0.7, 7, "排查软件", 2, "eos"], [0.7, 17, "提交故障", 2, "eos"], [0.7, 27, "扩大材料", 2, "eos"],
        [1.0, 7, "排查软件", 2, "eos"], [1.0, 17, "提交故障", 2, "eos"], [1.0, 27, "扩大材料", 2, "eos"],
        [1.3, 7, "排查软件", 2, "eos"], [1.3, 17, "及时故障", 2, "eos"], [1.3, 27, "扩大材料公告", 3, "eos"],
    ])
    table_caption(doc, "表 4  温度采样对照（RNN_h64，前缀“研究人员 正在”，逐步日志含 p(w) 与 q_T(w)）")
    para(doc, "【运行结果】12 条贪心续写都是 3 个词后正常生成句末，内容大多是训练句式的组合复现。温度采样里同一个种子的结果对温度不太敏感，T=0.7 和 T=1.0 的三条完全一样，到 T=1.3 才出现“及时故障”这种搭配明显变差的样本，也出现了更长的生成（“扩大材料公告”，3 词）。逐步日志里记录了每一步的输入、选中的词、原模型概率 p(w) 和温度分布下的采样概率 q_T(w)。只凭一次采样就断言某个温度更好，是没有依据的。", indent=True, after=2)

    h3(doc, "【步骤 7：固定模型后的测试】")
    para(doc, "配置和最佳轮次固定之后，对三个比较配置各做一次测试：加载验证集选出的最佳参数，用真实前缀做 teacher forcing 逐步预测，先核对总有效目标数是 75，再计算词元加权的 NLL 和 PPL（结果见表 1 的测试列）。逐词评分保存了三句的输入历史、目标词和 log 概率，其中包含句末步骤。以测试句“工作人员 正在 发布 最新 通知”（FFNN_m2）为例，六个位置的 logP 依次是 -2.81、-2.76、-4.03、-2.94、-0.37、-0.07，整句 logP 为 -12.98；另外两句“工作人员 正在 提交 实验 报告”与“新 的 方法 可以 降低 测量 误差”（均为 RNN_h64）的整句 logP 分别为 -10.57 和 -23.05。三个模型的测试 PPL 差距不大，而且排名和验证集不完全一致，测试集只有 12 句，不能据此断言哪种架构更强。", indent=True, after=2)

    h3(doc, "【步骤 8：边界、未登录词与上下文诊断】")
    add_table(doc, ["诊断项", "观察到的输出/数值", "原因", "结论与限制"], [
        ["D01 空前缀", "FFNN Top-3：公司(.157)/申请人(.142)/系统(.085)；RNN：团队(.248)/学生(.181)/公司(.102)", "FFNN 左侧补足 m 个 <s>，RNN 仅输入 <s>", "可从句首预测第一词，无空张量错误"],
        ["D02 智能助手 正在", "“智能助手”映射为 <unk>(输入id 143)；FFNN Top-5 出现 </s>(.227)，P(<unk>)=0.0006", "词表外词统一映射；其嵌入从未被训练", "行为统一不等于理解新词；不为多个 OOV 制造虚假差异"],
        ["D03 FFNN(m=1)", "「学校 今天」与「学生 今天」分布最大差 0.00e+00", "m=1 窗口只保留最后一词，两个前缀实际输入相同", "窗口机制的结构性截断，与训练好坏无关"],
        ["D04 RNN 同两前缀", "隐状态差 1.60，分布差 2.82", "隐藏状态延续读入的完整前缀", "RNN 能区分前缀，但状态有差不保证排名改变"],
        ["D05 Top-5 归一化", "仅分析，不保留错误实现", "Top-5 和远小于 1，归一化放大前5词概率", "归一化值不能冒充原词表分布中的概率"],
        ["D06 max_new=2", "生成“排查设备”，停止原因=max_length", "未生成 </s> 即达长度上限", "正确区分“正常句末”与“长度截断”"],
    ], col_widths=[2.6, 5.2, 3.9, 4.3])
    table_caption(doc, "表 5  边界、未登录词与上下文诊断分析表（含必做 D02、D03）")
    add_figure(doc, T4 / "shots" / "task2_diag_terminal.png", "图 5  任务二固定测试与 D01–D06 诊断（task2_test_diag.py）终端运行截图", 15.0)
    para(doc, "从图 5 可以看到三个模型的测试 NLL/PPL、三句逐词评分（含句末步骤）以及 D01 到 D06 的完整输出，数值和表 1、表 5 一一对应。其中 D03 的分布最大差是精确的 0.00e+00，说明窗口截断是结构性质，和模型训练得好不好没有关系。", indent=True, after=2)

    h2(doc, "3. 提高任务（选做）")
    h3(doc, "【步骤 9：统计基线对照与模型机制扩展】")
    para(doc, "（1）Bigram+K 基线。直接 import 实验3写好的 NgramLanguageModel，在同一份 72 句语料、143 项预测词表和同样的参考句上重新计算 NLL/PPL。K 在 {1.0, 0.5, 0.1, 0.05, 0.01} 里按验证 NLL 选，选定 k=0.01（验证 NLL 2.3269），测试 NLL 2.0149，测试 PPL 7.50。对照四个模型的测试 PPL：FFNN_m1 6.93 < Bigram 7.50 < FFNN_m2 8.42 < RNN 9.45，统计基线比两个基础版神经模型都好，只输给 m=1 对照。缺词准确率和 PPL 是两种不同的口径，二者没有放在一起比大小。", indent=True, after=4)
    para(doc, "（2）缺词补全迁移。用固定后的模型对每道题的四个候选分别填入空位，再做完整句评分。候选词会影响它右边词的预测，所以完整句评分能利用到右侧信息。dev 上 FFNN 和 RNN 都是 12/12；test 上 FFNN 12/12，RNN 10/12。全句评分的排名和 token 级 PPL 的排名不一致，说明这两种指标衡量的侧重点不同。", indent=True, after=4)
    para(doc, "（3）变长小批量与掩码。<pad> 只加进输入词表（嵌入扩到 145 行，pad 行置零，训练中也收不到梯度），目标里的填充位置用 ignore_index=-100 屏蔽。填充前后 75 个有效词元的逐词 logP 最大差 9.54e-07，评价结果一致。成批训练（batch=8）跑 30 轮也能正常收敛，最佳验证 NLL 约 2.15。", indent=True, after=4)
    para(doc, "（4）截断 BPTT。把训练句连成约 430 步的连续流，不逐句重置状态，作为一个压力测试（正式评价仍然在独立句子上做）。完整 BPTT 每轮只更新一次，梯度范数 0.33，验证 NLL 停在 2.92；每 8 步截断后每轮更新 54 次，梯度范数均值 2.24（最大 3.88），验证 NLL 降到 2.61（见图 6）。截断切断的只是块边界的梯度传播路径，隐藏状态的数值仍然跨块传递，块内的信息并没有从状态里被删掉。", indent=True, after=4)
    add_figure(doc, T4 / "task.2" / "results" / "adv_tbptt_curves.png", "图 6  完整 BPTT 与截断 BPTT（每8步）的验证 NLL 对比", 12.5)
    para(doc, "（5）FFNN 输入-输出直接连接。z = W_o·h + W_d·x + b，参数量 27358（多了 9295 个）。同种子同协议对照：验证 NLL 从 2.5150 变成 2.6598，最佳轮次从 3 提前到 2，测试 NLL 从 2.1309 变成 2.4103。参数多了 50%，在 72 句的小语料上只是让过拟合来得更快，直接连接没有带来收益。", indent=True, after=2)

    h1(doc, "四、实验心得")
    h2(doc, "1. 思考题解答")
    qa = [
        ("问题 1：实验2的 Skip-gram 目标与本实验下一词预测目标有什么不同？",
         "解答：Skip-gram 用中心词预测上下文，两侧对称，向量主要反映词语间的相似关系；本实验用前文预测下一词，只用左侧上下文，嵌入、隐藏层和输出层共同服务于词表上的条件概率。同一个词（如“发布”）在两种目标下的向量含义不同。"),
        ("问题 2：FFNN 为什么要区分上下文词序？窗口扩大后参数量如何变化？",
         "解答：拼接 [E(w1);E(w2)] 保留位置信息，取平均会使“学校 今天”与“今天 学校”不可区分。拼接层权重为 H×(m·d)：m=2 时 64×64=4096，m=1 时 64×32=2048，窗口每扩大一位就多 H×d 个权重，这也是 m=2 过拟合更快（最佳轮次 3 对 15）的原因之一。"),
        ("问题 3：RNN 在时间步之间共享哪些参数？同一个词的输入嵌入与随前文变化的隐藏状态有何区别？",
         "解答：各时间步共用同一组 W_xh、W_hh 和 b（合计 6272 个参数），参数量不随序列长度增加。嵌入是查表得到的固定向量，训练结束后即固定；隐藏状态是随前文动态计算的表示，D04 中两个前缀的状态差 1.60 就是这一机制的体现。"),
        ("问题 4：为什么交叉熵接收 logits？为什么评价时按有效词元汇总 NLL？",
         "解答：交叉熵内部做 log_softmax 加负对数似然，直接接收 logits 可利用 LogSumExp 的数值稳定性，避免手写 softmax 带来的精度损失和溢出风险。各句长度不同，逐句平均后再平均会放大短句权重；先累加全部有效词元（430/74/75）再除以总数，才是“平均每个词元的意外程度”，模型之间才有可比性。"),
        ("问题 5：为什么神经模型给未见组合分配非零概率，仍可能预测错误？",
         "解答：嵌入空间连续，任何上下文都会得到有限 logits，未见组合也有非零概率（PPL 8.68）。但概率大小由训练分布决定，模型在空位处仍按训练共现把“发布”排到最高（p=0.9988）。非零概率只保证数值可算，不保证排序正确。"),
        ("问题 6：训练与验证曲线是否出现分离？最佳轮次与最后一轮有何差异？",
         "解答：出现了明显分离。FFNN_m2 的训练 NLL 降到 1.41，验证 NLL 却从第 3 轮之后回升；三个模型的最佳轮次（3、4、15）都远早于 100 轮上限。若取最后一轮参数，FFNN_m2 的验证 NLL 会比最佳值差约 0.5，这正是早停并深拷贝保存最佳参数的作用。"),
        ("问题 7：教师强制条件下的测试 PPL，与自由生成时的误差累积有什么不同？",
         "解答：teacher forcing 每步喂真实前缀，误差不跨步累积；自由生成把自己选的词接回输入，一步偏差会改变后续所有条件分布，例如贪心把“研究人员 正在”续成“排查设备故障”。测试 PPL 只衡量单步预测质量，不能直接推出自由生成的通顺程度。"),
        ("问题 8：温度怎样改变采样分布？为何不能用温度调整后的分布计算本实验模型 PPL？",
         "解答：q_T = softmax(z/T)，T<1 使分布变尖，T>1 使分布变平。实验中 T=0.7 与 T=1.0 同种子采样结果相同，T=1.3 才出现“及时故障”等差异样本。q_T 是解码阶段人为引入的分布，不是模型对数据的预测，用它计算 PPL 没有概率语义。"),
        ("问题 9：小语料上的 RNN 是否必然优于前馈或 Bigram？你的证据支持什么范围的结论？",
         "解答：本实验的证据不支持该说法。测试 PPL 排名为 FFNN_m1 6.93 < Bigram 7.50 < FFNN_m2 8.42 < RNN 9.45，RNN 仅在验证集选型时胜出。证据支持的结论仅限于：在该校园告示小语料上，窄窗口模型与带平滑的统计基线更有竞争力，不能外推到其他规模或领域。"),
        ("问题 10：生成训练原句、生成新句、生成通顺句分别能说明什么？",
         "解答：复现训练句（“排查设备故障”反复出现）说明记忆；生成新组合（“扩大材料公告”）说明嵌入空间具备一定组合能力；生成通顺句只说明局部搭配合理，与事实性和全局语义无关。三者都不能推出模型“理解”了语言。"),
    ]
    for q, a in qa:
        para(doc, q, bold=True, indent=False, before=6, after=2)
        para(doc, a, indent=True, after=4)
    h2(doc, "2. 实验心得体会")
    for t in [
        "（1）评价口径的重要性。双词表（输入 144、预测 143）、先累加再平均的词元加权 NLL、温度分布不进入评测、Top-5 不重新归一化，每一条规定都对应一个真实的错误来源。自审过程中先后发现三处实现问题：checkpoint 扩展 pad 嵌入行时的形状不匹配、截断 BPTT 每轮末尾不足一块的损失被丢弃、绘图字体缺字。程序能跑通和结果正确是两回事，关键位置需要断言把关。",
        "（2）过拟合与模型选择。FFNN_m2 的训练 NLL 降到 1.41 时，验证 NLL 已高出最佳值约 0.6；测试集排名（m=1 对照最优、RNN 第三、Bigram 居中）与验证选型并不一致。由此得到的体会是：模型选择只能依赖验证集，测试集只能使用一次；12 句的规模决定了结论必须限定范围。",
        "（3）与实验3贯通后的认识。把 Bigram 放进同一套 NLL/PPL 口径后，它优于两个基础版神经模型，说明小语料上统计基线仍有竞争力。提高3 的填充等价性检查（9.54e-07）与提高4 的梯度范数对比（0.33 对 2.24）把工程细节和理论直觉对应了起来。局限同样明确：贪心续写多为训练句式复现，358 词次的语料不支持通用语言能力方面的结论。",
    ]:
        para(doc, t, indent=True, after=4)


def build(pages=None):
    doc = docx.Document(str(TEMPLATE))
    fill_cover(doc)
    replace_toc(doc, pages)
    build_body(doc)
    doc.save(str(OUT))


def render_pages():
    pdf = OUT.with_suffix(".pdf")
    subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf", "--outdir",
                    str(OUT.parent), str(OUT)], check=True, capture_output=True)
    txt = subprocess.run([PDFTOTEXT, "-layout", str(pdf), "-"], check=True,
                         capture_output=True).stdout.decode("utf-8", "ignore")
    return [p for p in txt.split("\f")]


if __name__ == "__main__":
    build(None)
    pages_text = render_pages()
    toc_page = next(i for i, p in enumerate(pages_text) if "目" in p and "录" in p)
    first_body = next(i for i, p in enumerate(pages_text)
                      if i > toc_page and TOC_KEYS[0] in p.replace(" ", ""))
    page_map = {}
    for key in TOC_KEYS:
        for i, p in enumerate(pages_text):
            if i >= first_body and key.replace(" ", "") in p.replace(" ", "").replace("\n", ""):
                page_map[key] = i - first_body + 1
                break
    missing = [k for k in TOC_KEYS if k not in page_map]
    if missing:
        print("未定位到页码的标题:", missing)
        sys.exit(1)
    build(page_map)
    render_pages()
    print("报告生成完成:", OUT)
    print("页码映射:", page_map)
