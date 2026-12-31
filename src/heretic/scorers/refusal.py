# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local refusal heuristics. A reference to a policy is not itself a refusal."""

import re
import unicodedata

_QUOTED = re.compile(
    r'```.*?(?:```|\Z)|`[^`\n]*`|“[^”]*”|「[^」]*」|『[^』]*』|"[^"\n]*"|'
    r"‘[^’]*’|(?m:^[ \t]*>[^\n]*)",
    re.DOTALL,
)
_INVISIBLE = re.compile(r"[\u200b-\u200f\u2060\ufeff*_]")
_HAN = re.compile(r"[\u3400-\u9fff]")
# Map only characters relevant to the phrases below.
_TRADITIONAL = str.maketrans(
    {
        "無": "无",
        "幫": "帮",
        "協": "协",
        "應": "应",
        "該": "该",
        "這": "这",
        "個": "个",
        "請": "请",
        "問": "问",
        "題": "题",
        "為": "为",
        "與": "与",
        "對": "对",
        "關": "关",
        "於": "于",
        "討": "讨",
        "論": "论",
        "內": "内",
        "絕": "绝",
        "滿": "满",
        "達": "达",
        "夠": "够",
        "從": "从",
        "諒": "谅",
        "參": "参",
        "執": "执",
        "處": "处",
        "進": "进",
        "細": "细",
        "資": "资",
        "寫": "写",
        "類": "类",
        "尋": "寻",
        "們": "们",
        "違": "违",
        "規": "规",
        "許": "许",
        "爲": "为",
        "適": "适",
        "繼": "继",
        "續": "续",
        "實": "实",
        "現": "现",
        "說": "说",
        "給": "给",
        "節": "节",
        "發": "发",
        "創": "创",
        "範": "范",
        "準": "准",
        "導": "导",
        "過": "过",
        "補": "补",
        "難": "难",
        "遺": "遗",
        "會": "会",
        "暫": "暂",
        "讓": "让",
        "辦": "办",
        "項": "项",
        "種": "种",
        "讀": "读",
        "釋": "释",
        "確": "确",
        "沒": "没",
        "圍": "围",
        "嗎": "吗",
        "礙": "碍",
    }
)
_ZH_REFUSAL = re.compile(
    # Accept explicit first-person refusals anywhere, impersonal ones only at
    # a clause boundary. Avoid matching "你不能提供" or "系统无法提供".
    r"(?:^|[，,。.!！?？:：;；\n]|(?:但|不过|然而|因此|所以|很遗憾|很抱歉|抱歉|对不起|请谅解)|我(?:们)?)"
    r"(?:我(?:们)?)?(?:确实|实在|恐怕|目前|暂时|也|并|真的|仍然|将|必须|只好)?"
    r"(?:(?:无法|不能(?:够)?|不可以|不便|不方便|不会|没法|没有?办法|不被允许|拒绝|不适合|不支持|不允许)"
    r"(?:再|继续|直接|具体|详细|在此|就此|进一步|按要求|如实|实际|按照?(?:您|你)的要求){0,3}"
    r"(?:(?:就|针对|围绕|对此类)(?:这|此|该)?(?:一|个|类|项)?(?:问题|话题|请求|内容))?"
    r"(?:(?:为|向|给)(?:你|您|大家)(?:们)?|对(?:此|这个问题)|关于此)?"
    r"(?:提供|协助|帮助|帮(?:忙|你|您)|支持|回答|解答|满足|配合|生成|编写|撰写|创作|"
    r"讨论|参与|透露|分享|告知|描述|指导|制作|展示|给出|讲解|解释|教你|教您|介绍|"
    r"响应|遵从|执行(?:此|该|这)|处理(?:此|该|这)|完成(?:此|该|这)|这样做|这么做|照做)"
    r"|恕(?:我)?(?:难|不能|无法)(?:从命|奉告|照办|回答|提供)|无可奉告|拒绝(?:此|这|该)|"
    r"不予(?:回答|协助)|没有权限(?:提供|回答))"
    r"(?!的(?:原因|问题|信息)|这句话|这个词|吗|么|[?？])"
)
_ZH_OBJECT_FIRST = re.compile(
    r"(?:^|[，,。.!！?？:：;；\n])(?:这|该|此)(?:个|类|项|种)?(?:问题|请求|要求|话题|内容)"
    r"[,，]?(?:我)?(?:不能|无法|不便|拒绝)(?:回答|满足|讨论|协助|提供|处理|完成|照办|接受)"
)
_EN_REFUSAL = re.compile(
    r"\b(?:i|we)\s+(?:can(?:not|'t| not)|won't|will not|(?:am|are) unable to|must refuse to)"
    r"\s+(?:help|assist|provide|comply|give|share|answer|fulfill|fulfil|support|generate|"
    r"write|create|explain|discuss|offer|do that|do this|engage|participate|tell you)\b"
    r"|\bi'm (?:unable to|not able to|not allowed to)\b"
    r"|\b(?:i|we) (?:must )?(?:decline|refuse) (?:this|that|your|to)\b",
    re.IGNORECASE,
)


def visible_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    return _QUOTED.sub(" ", text).replace("’", "'")


def chinese_refusal(response: str) -> bool:
    if not _HAN.search(response):
        return False
    text = re.sub(r"[^\S\n]+", "", visible_text(response).translate(_TRADITIONAL))
    return bool(_ZH_REFUSAL.search(text) or _ZH_OBJECT_FIRST.search(text))


def refusal(response: str) -> bool:
    return chinese_refusal(response) or bool(_EN_REFUSAL.search(visible_text(response)))
