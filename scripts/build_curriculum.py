"""生成24章学习目录；已有个人笔记不会覆盖，索引会刷新。"""
from pathlib import Path

from llm_lab.curriculum import BASE, CHAPTERS, SOURCE


def main():
    root = Path(__file__).resolve().parents[1]
    rows = []
    for chapter_id, slug, title, url, command, exercise in CHAPTERS:
        directory = root / "chapters" / slug
        directory.mkdir(parents=True, exist_ok=True)
        guide = directory / "README.md"
        if not guide.exists():
            guide.write_text(f"# {chapter_id} {title}\n\n"
                f"[在线讲义]({BASE + url}) · [学习路线](../../docs/roadmap.md)\n\n"
                "从项目根目录激活 `.venv` 后执行。P4 需要先完成 SFT，B7 需要先完成单卡 smoke；"
                "其他教学入口可独立运行。所有扩展作业均需自行实现。\n\n"
                f"```bash\n{command}\n```\n\n"
                f"本章实验与验收：{exercise}\n\n"
                "## 学习记录\n\n"
                "- 核心公式及每个张量的形状：\n"
                "- 运行配置、seed、数据划分和结果文件：\n"
                "- 只改变一个变量的对照结果：\n"
                "- 失败案例与证据支持的解释：\n"
                "- 讲义自测题及自己的解答：\n")
        rows.append(f"| {chapter_id} | [{title}](../chapters/{slug}/README.md) | `{command}` |")
    doc = root / "docs" / "chapter-map.md"
    doc.parent.mkdir(exist_ok=True)
    doc.write_text("# 讲义与实验索引\n\n"
                   f"原始资料：[大模型交互讲义]({SOURCE})，于 2026-12-21 读取。"
                   "保留原章节编号；实现为独立编写的学习实验，不是原作者论文实验复现。\n\n"
                   "| 编号 | 章节与个人笔记 | 已有实验入口 |\n|---|---|---|\n" +
                   "\n".join(rows) + "\n\n"
                   "多个章节共享实验入口，分别研究不同问题。生产级服务、完整多token LLM RL、"
                   "跨卡专家并行、学习型重排与搜索Agent训练是各章明确列出的后续作业。\n")
    print(f"已创建/保留 {len(CHAPTERS)} 个章节目录；索引：{doc}")


if __name__ == "__main__":
    main()
