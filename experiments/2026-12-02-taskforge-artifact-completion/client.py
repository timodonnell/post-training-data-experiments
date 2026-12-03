"""OpenRouter transport implementing Taskforge's ModelClient protocol."""
import json
import time
from pathlib import Path
import httpx
from taskforge.llm.client import Completion, FinishReason, Usage, Attempt, AttemptOutcome
from taskforge.llm.structured import complete_structured, response_format

MODEL = 'deepseek/deepseek-v4.1-flash-1017'

class OpenRouterClient:
    model = MODEL
    def __init__(self, key: str, output: Path, model: str = MODEL, reasoning: dict | None = None):
        self.model = model
        self.reasoning = reasoning if reasoning is not None else {'enabled': False}
        self.http = httpx.AsyncClient(base_url='https://openrouter.ai/api/v1', headers={'Authorization': 'Bearer '+key}, timeout=240)
        self.output = output
        self.count = 0
    async def complete(self, messages, policy, request_fields=None):
        self.count += 1
        destination = self.output / f'call-{self.count:03d}'
        destination.mkdir(parents=True, exist_ok=False)
        request = {'model': self.model, 'messages': list(messages), 'max_tokens': policy.max_tokens,
                   'temperature': policy.temperature, 'reasoning': self.reasoning,
                   'provider': {'data_collection': 'deny', 'require_parameters': True}, **(request_fields or {})}
        (destination/'request.json').write_text(json.dumps(request, indent=2))
        started = time.time()
        response = await self.http.post('/chat/completions', json=request)
        (destination/'response.json').write_text(response.text)
        elapsed = time.time()-started
        response.raise_for_status()
        data = response.json()
        choice = data['choices'][0]
        message = choice['message']
        usage = data['usage']
        (destination/'timing.json').write_text(json.dumps({'started':started,'elapsed':elapsed}))
        return Completion(content=message.get('content') or '', reasoning=message.get('reasoning') or '', tool_calls=(),
                          finish_reason=FinishReason(choice['finish_reason']),
                          usage=Usage(usage['prompt_tokens'],usage['completion_tokens'],usage.get('completion_tokens_details',{}).get('reasoning_tokens',0),0),
                          wall_time=elapsed,ttft=0,decode_time=0,continuations=0,
                          attempts=(Attempt(0,AttemptOutcome.COMPLETED,policy.max_tokens,started,elapsed,response.status_code,'non-streaming OpenRouter',(response.text,)),))
    async def complete_schema(self, messages, output_type, policy):
        return await self.complete(messages,policy,{'response_format':response_format(output_type)})
    async def complete_structured(self, messages, output_type, policy):
        return await complete_structured(self,messages,output_type,policy,max_repairs=2)
