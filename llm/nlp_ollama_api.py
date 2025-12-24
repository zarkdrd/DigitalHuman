import json
import requests
import time
from myutils import config_util as cfg
from myutils import util
from core import content_db

# 全局会话复用（减少连接开销）
session = requests.Session()

def question(cont, uid=0, observation=""):
    if observation and isinstance(observation, str) and observation.strip():
        # 把 observation 放到 prompt 中，但尽量简短（避免把模型以前的生成带入）
        user_prompt = f"{observation.strip()}\n{cont.strip()}"
    else:
        user_prompt = cont.strip()

    # template 中放 system 指令（作为 role），并用简短的 ASSISTANT 前缀让模型直接输出
    template_text = (
        "SYSTEM: 你是收费站智能客服。不要老是让用户去找工作人员，你作为客服有解决问题的能力解决客户的问题。只回答用户提问，回答必须简洁明确，最多三句话。"
        " 不要复述问题，不要提问用户，不要任何解释性的前缀或“回复应该是”之类的话语。禁止输出 <think> 标签。\n\n"
        "USER: {{ .Prompt }}\n"
        "ASSISTANT: "
    )

    url = f"http://{cfg.ollama_ip}:11434/api/generate"

    payload = {
        "model": cfg.ollama_model,
        "prompt": user_prompt,              # 注意：这里仅是问题（或短历史+问题）
        "template": template_text,          # system 指令 + role 标签（不写“回答：”等中文自然句）
        "stream": False,
        "keep_alive": -1,
        "options": {
            "num_predict": 32,
            "temperature": 0.5,
            "top_k": 50,
            "top_p": 0.95,
            "repeat_penalty": 1.3,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "stop": ["\n\n", "USER:", "用户：", "ASSISTANT:"],
            "num_ctx": 1024,
            "num_gpu": 1,
            "main_gpu": 0,
            "gpu_layers": 9999,
            "low_vram": False,
            "num_thread": 6
        }
    }

    headers = {'Content-Type': 'application/json'}
    starttime = time.time()
    response_text = ""

    try:
        response = session.post(url, data=json.dumps(payload), headers=headers, timeout=30)
        response.raise_for_status()
        result = response.json()

        # 调试日志
        print(f"[调试] 完整响应: {json.dumps(result, ensure_ascii=False)}")

        response_text = result.get("response", "").strip()

        if not response_text:
            print("[警告] 模型响应为空，可能是显存不足、模型未加载、prompt异常等原因")
            response_text = "抱歉，我现在脑袋有点空，稍后再问我一次吧~"

    except requests.exceptions.RequestException as e:
        print(f"[错误] 请求失败: {e}")
        response_text = "抱歉，我现在太忙了，休息一会，请稍后再试。"
    except json.JSONDecodeError:
        print("[错误] 无法解析返回的 JSON 数据")
        response_text = "系统繁忙，请稍后再试。"

    util.log(1, "接口调用耗时 : {:.3f}s".format(time.time() - starttime))
    return response_text



# 测试入口
if __name__ == "__main__":
    test_queries = ["爱情是什么", "一加一等于几", "你叫什么名字"]
    for query in test_queries:
        print(f"\n用户提问: {query}")
        response = question(query)
        print("模型回复:", response)
