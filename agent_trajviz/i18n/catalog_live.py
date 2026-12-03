"""Simplified Chinese labels for manual local source refresh."""

ZH_CN = {
    "Live source": "动态源记录",
    "Manual refresh of the local JSONL file selected at launch. Only that file is read; "
    "sub-agent transcripts stored in other files are not included.":
        "手动刷新启动时指定的本地 JSONL 文件。仅读取该文件，不包含存储在其他文件中的子智能体对话记录。",
    "Refresh live source": "刷新动态源记录",
    "Accept replacement": "接受替换记录",
    "Open or refresh the configured local JSONL source.": "打开或刷新已配置的本地 JSONL 源记录。",
    "Another trajectory is displayed. Refresh to open the configured source.": "当前显示另一条轨迹。刷新可打开已配置的源记录。",
    "Snapshot loaded. Refresh to inspect new records.": "快照已加载。刷新可查看新记录。",
    "Snapshot updated from the configured source.": "已根据配置的源记录更新快照。",
    "No new complete records. The displayed snapshot is unchanged.": "没有新增的完整记录，当前快照未变化。",
    "The final record is still being written. The previous snapshot is unchanged.": "最后一条记录仍在写入，先前快照未变化。",
    "Waiting for complete records in the configured source.": "正在等待已配置源中的完整记录。",
    "The source contains an invalid complete record. The previous snapshot is unchanged.": "源文件包含无效的完整记录，先前快照未变化。",
    "This source is not a supported native JSONL recording.": "此源不是受支持的原生 JSONL 记录。",
    "The source was replaced. Accept the replacement to load a new snapshot.": "源文件已被替换，接受替换记录后可加载新快照。",
    "The source was rewritten. Accept the replacement to load a new snapshot.": "源文件已被改写，接受替换记录后可加载新快照。",
    "The source was truncated. Accept the replacement to load a new snapshot.": "源文件已被截短，接受替换记录后可加载新快照。",
    "The replacement source was loaded as a new snapshot.": "替换后的源记录已作为新快照加载。",
    "The rewritten source was loaded as a new snapshot.": "改写后的源记录已作为新快照加载。",
    "The truncated source was loaded as a new snapshot.": "截短后的源记录已作为新快照加载。",
    "The source changed while it was read. Refresh again.": "读取期间源文件发生变化，请再次刷新。",
    "The source exceeds the inspection limit. The previous snapshot is unchanged.": "源文件超出检查限制，先前快照未变化。",
    "The configured source is unavailable. The previous snapshot is unchanged.": "已配置的源记录不可用，先前快照未变化。",
    "The configured source cannot be read safely. The previous snapshot is unchanged.": "无法安全读取已配置的源记录，先前快照未变化。",
    "The source could not be refreshed. The previous snapshot is unchanged.": "无法刷新源记录，先前快照未变化。",
    "The displayed trajectory changed. Refresh the configured source again.": "当前显示的轨迹已变化，请重新刷新已配置的源记录。",
    "Snapshot ready to display.": "快照已准备好显示。",
    "Last accepted live revision {revision} · {steps} steps.": "最近接受的动态记录版本 {revision}，共 {steps} 个步骤。",
    "Tool calls still waiting for a result at the end of this snapshot: {count}. Until their results "
    "arrive, the Tool Success and Issues cards count them as calls with no recorded outcome.":
        "此快照末尾仍在等待结果的工具调用：{count} 个。在结果返回之前，“工具成功率”和“问题”卡片会将它们计为未记录结果的调用。",
    "Tool calls still waiting for a result at the end of this snapshot: {count}. Until their results "
    "arrive, the Tool Success and Issues cards count them as failed.":
        "此快照末尾仍在等待结果的工具调用：{count} 个。在结果返回之前，“工具成功率”和“问题”卡片会将它们计为失败。",
    "Tool calls still waiting for a result at the end of this snapshot: {count}. Until their results "
    "arrive, the Tool Success and Issues cards count {failed} of them as failed and the others as calls "
    "with no recorded outcome.":
        "此快照末尾仍在等待结果的工具调用：{count} 个。在结果返回之前，“工具成功率”和“问题”卡片会将其中 {failed} 个计为失败，"
        "其余计为未记录结果的调用。",
    "The last failed tool call has no successful tool call in a later step of this snapshot, "
    "so no recovery is recorded yet and Issues may report that the agent did not recover.":
        "此快照中，最近一次失败的工具调用之后的步骤里还没有成功的工具调用，因此尚未记录到恢复，“问题”中可能会显示智能体未能恢复。",
}
