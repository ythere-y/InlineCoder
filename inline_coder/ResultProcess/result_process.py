import json
from typing import Dict, List, Optional


class ResultProcess:
    @staticmethod
    def with_downstream_parse(
        target_signature: str, gen_prediction: dict
    ) -> Dict[str, str]:
        """Parse LLM generation response to extract target function and downstream info."""
        try:
            if isinstance(gen_prediction, str):
                data = json.loads(gen_prediction)
            else:
                data = gen_prediction

            target_fn = data.get("target_function_body", "")
            down_stream = data.get("down_stream", "")
            return {
                "target_function": target_fn,
                "down_stream": down_stream,
            }
        except Exception:
            return {"target_function": "", "down_stream": ""}


class DownStreamAttach:
    @staticmethod
    def GetUsefuleDownStreams(
        target_function_name: str,
        function: str,
        ai_pred_downstream: str,
        candidate_functions: list,
    ) -> list:
        """Filter useful downstream functions from candidates."""
        if not ai_pred_downstream or not candidate_functions:
            return []
        useful = []
        for down_name in ai_pred_downstream.replace(",", "").split():
            for cand in candidate_functions:
                if cand.get("function_name", "") == down_name:
                    useful.append(cand)
        return useful
