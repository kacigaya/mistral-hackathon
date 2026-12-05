---
name: mistral-api
description: Integrate or debug Mistral Large 4 in the hackathon copilot. Use for model selection, tool calls, structured drafts, and Rule 5 approval.
---

# Mistral API

1. Use Mistral Large 4 for orchestration. Check the [model documentation](https://docs.mistral.ai/models/mistral-large-4-0.md) for the API model ID. Load the API key from the runtime environment.
2. Give the copilot narrow tools that read forecast, anomaly, and restriction data. Validate the tool name and arguments before dispatch. Use parameterized ClickHouse queries. Return each tool result with its original call ID. Set a limit on tool rounds. [Function calling](https://docs.mistral.ai/inference/conversations/function-calling)
3. Use the Timestral outputs as evidence for the farmer's draft. Preserve the forecast date, horizon, and uncertainty. If data is missing, report the gap. Keep the draft pending until the designated teammate makes the Rule 5 decision in ClickHouse.
4. Trace model calls, tools, and queries in Langfuse. Remove secrets and personal identifiers from outbound payloads. Test a valid tool call, a rejected tool call, and a draft that stays pending without a reviewer decision.
