"""从雾凇词库及可选的本地短句生成混拼扩展包。仅在生成时需要 pypinyin。"""

import argparse
import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from pypinyin import lazy_pinyin

ROOT = Path(__file__).resolve().parents[3]
HAN = re.compile(r"[\u4e00-\u9fff]+")
PRONOUNS = "我你他她"
# 只提升已收录的口语搭配，不把常用前缀与所有词做笛卡尔积。
PREFIXES = set(
    "我们 你们 他们 这个 那个 这些 那些 一个 这样 还有 现在 可以 怎么 "
    "需要 就是 然后 没有 什么 直接 已经 帮我 我想 你先".split()
)


def read_lexicon(directory):
    weights = {}
    readings = {}
    for stem in ("base", "ext", "tencent"):
        with (directory / f"{stem}.dict.yaml").open(encoding="utf-8-sig") as source:
            for line in source:
                fields = line.rstrip("\r\n").split("\t")
                word = fields[0]
                if not 2 <= len(word) <= 7 or not HAN.fullmatch(word):
                    continue
                weight = int(fields[-1]) if fields[-1].isdigit() else 100
                if word in weights and weights[word] >= weight:
                    continue
                weights[word] = weight
                if stem != "tencent" and len(fields) >= 2:
                    readings[word] = fields[1]
    return weights, readings


def count_spans(lines):
    """每行只计一次。跨词边界取连续片段，保留标点、空格等分隔。"""
    counts = Counter()
    for line in lines:
        spans = set()
        for text in HAN.findall(line):
            for size in range(2, min(7, len(text)) + 1):
                spans.update(text[i : i + size] for i in range(len(text) - size + 1))
        counts.update(spans)
    return counts


def edge_support(weights, counts):
    """同一方向、同一相邻字的长词只提供一份证据。"""
    if not counts:
        return Counter()
    contexts = defaultdict(set)
    for word in weights:
        for size in range(3, min(5, len(word) - 1) + 1):
            prefix, suffix = word[:size], word[-size:]
            if counts[prefix[:2]] or counts[prefix[-2:]]:
                contexts[prefix].add((1, word[size]))
            if suffix != prefix and (counts[suffix[:2]] or counts[suffix[-2:]]):
                contexts[suffix].add((-1, word[-size - 1]))
    return Counter({part: len(neighbors) for part, neighbors in contexts.items()})


def build_entries(weights, counts, edges):
    entries = {}
    # 如果一个库外片段每次都以同一常用双字词续完，保留长串，
    # 避免把该词的首字当作独立的句尾去干扰同音词。
    bound_prefixes = {
        word[:-1] for word, count in counts.items()
        if len(word) >= 4 and count >= 2 and counts[word[:-1]] == count
        and weights.get(word[-2:], 0) >= 20000 and word[:-1] not in weights
    }

    def promote(word, weight):
        if weight > max(weights.get(word, 0), entries.get(word, 0)):
            entries[word] = weight

    for word in weights:
        # 长词以人称领属结构起头，两个重叠的常用搭配支持在“的”后选字。
        if len(word) > 3 and word[1] in PRONOUNS and word[2] == "的":
            prefix = word[:3]
            support = min(weights.get(prefix[:2], 0), weights.get(prefix[1:], 0))
            if support >= 150000 and prefix not in weights:
                promote(prefix, support // 50)

        # “没有 + 名词”也可能是“没有 + 动词”，须另有肯定搭配支持。
        if word.startswith("没有") and len(word) in (4, 5):
            short = word[1:]
            if weights.get(word[2:], 0) >= 20000 and any(
                prefix + short in weights for prefix in "还留仍会拥具都另也我他你尚各需"
            ):
                promote(short, 18000)

        # 已有主谓宾和动宾搭配互相印证，补齐人称变化。
        if len(word) == 4 and word[0] in PRONOUNS and word[-1] in PRONOUNS:
            verb = word[1:3]
            if weights.get(verb, 0) >= 5000 and verb[-1] in "给诉问醒教帮找接陪理看":
                for obj in PRONOUNS:
                    if obj != word[0] and verb + obj in weights:
                        promote(word[:3] + obj, 1500 if obj == "她" else 4000)

        if len(word) == 3 and word[0] in "先再去" and word[1] == word[2]:
            for prefix in "先再":
                promote(prefix + word[1:], 5000)

        if len(word) == 4:
            left, right = word[:2], word[2:]
            if left in PREFIXES and weights.get(right, 0) >= 200000:
                promote(word, 9000)
            # 即使整段没出现过，两个常用词已有的组合也应参与简拼竞争。
            support = min(counts[left], counts[right])
            if support >= 3 and left in weights and right in weights:
                promote(word, min(45000, 3500 * support))

    for word, count in counts.items():
        # 只增强公共词典中有基础频率且跨行复现的双字词。
        # 以原词频为基准，对数增长并封顶，减轻高频话题对同码词的挤占。
        if len(word) == 2:
            prior = weights.get(word, 0)
            if count >= 3 and prior >= 20000:
                boost = min(30, 4 * math.log2(1 + count / 2))
                promote(word, round(prior * (1 + boost)))
            continue
        if len(word) < 3 or len(set(word)) == 1:
            continue
        if count >= 2 and word in weights:
            promote(word, max(20000, weights[word]) * (1 + min(60, 2 * count)))
        if word in bound_prefixes:
            continue
        # 仅出现两次的库外片段须能拆成两个已有词。
        if count >= 2 and (
            word in weights or count >= 3
            or any(word[:i] in weights and word[i:] in weights for i in range(2, len(word) - 1))
        ):
            promote(word, min(1100000, 38000 * count))
        elif word in weights:
            promote(word, 14000)
    # 词首、词尾都可作为落点。要求多条公共词条和本地用法共同支持。
    for word, sources in edges.items():
        if sources >= 3 and max(counts[word[:2]], counts[word[-2:]]) >= 2:
            if word not in weights and word not in entries:
                entries[word] = min(sources, 10) * 500
    return entries


def spelling(word, readings):
    code = readings.get(word) or " ".join(lazy_pinyin(word))
    if len(code.split()) == len(word) and re.fullmatch("[a-z ]+", code):
        return code
    return ""


def initials(word, readings):
    code = "".join(s[0] for s in spelling(word, readings).split())
    # 只处理连续辅音，避开完整拼音和带元音的混拼。
    return code if re.fullmatch("[b-df-hj-np-tv-z]+", code) else ""


def render_initials(weights, readings, counts, edges):
    buckets = defaultdict(dict)
    for word, count in counts.items():
        if len(word) < 3 or len(set(word)) == 1:
            continue
        # 相邻字还在别处连用过，降低孤立截断片段的优先级。
        pairs = sum(counts[word[i : i + 2]] > count for i in range(len(word) - 1))
        if count == 1 and word not in weights:
            if not pairs or (len(word) == 3 and edges[word] < 3):
                continue
        code = initials(word, readings)
        if code:
            buckets[code][word] = min(count, 10) * 100 + pairs * 10 + 5 * (word in weights)

    # 每个已命中的编码只保护一个高频公共词，给个人片段留位置。
    preferred = {}
    if buckets:
        for word, freq in weights.items():
            if freq < 150000 or len(word) < 3:
                continue
            code = initials(word, readings)
            if code in buckets and freq > preferred.get(code, (0, ""))[0]:
                preferred[code] = (freq, word)

    rows = ["# Rime table\n# coding: utf-8\n#@/db_name\tmixed_initials.txt\n#@/db_type\ttabledb\n"]
    for code, options in sorted(buckets.items()):
        if code in preferred:
            options[preferred[code][1]] = 2000
        ranked = sorted(options.items(), key=lambda item: (-item[1], item[0]))
        for word, score in ranked[:2]:
            rows.append(f"{word}\t{code}\t{score}\n")
    return "".join(rows)


def render(entries, readings):
    rows = []
    for word, weight in entries.items():
        code = spelling(word, readings)
        if code:
            rows.append((code, -weight, word))
    body = "".join(f"{w}\t{code}\t{-neg}\n" for code, neg, w in sorted(rows))
    version = hashlib.sha256(body.encode()).hexdigest()[:12]
    return f'---\nname: mixed_phrases\nversion: "{version}"\nsort: by_weight\n...\n{body}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, help="本机 UTF-8 纯文本，一行一条，建议先过滤错字和敏感内容")
    parser.add_argument("--out", required=True, type=Path, help="存放扩展词典的目录")
    args = parser.parse_args()
    counts = Counter()
    if args.corpus:
        with args.corpus.open(encoding="utf-8-sig") as lines:
            counts = count_spans(lines)
    weights, readings = read_lexicon(ROOT / "cn_dicts")
    edges = edge_support(weights, counts)
    entries = build_entries(weights, counts, edges)
    output = args.out / "mixed_phrases.dict.yaml"
    content = render(entries, readings)
    table = args.out / "mixed_initials.txt"
    shortcuts = render_initials(weights, readings, counts, edges)
    if args.corpus and args.corpus.resolve() in (output.resolve(), table.resolve()):
        parser.error("语料文件不能与输出文件重名")
    args.out.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8", newline="\n")
    table.write_text(shortcuts, encoding="utf-8", newline="\n")
    print(f"{output}（{len(content.splitlines()) - 5} 条）")
    print(f"{table}（{len(shortcuts.splitlines()) - 4} 条）")


if __name__ == "__main__":
    main()
