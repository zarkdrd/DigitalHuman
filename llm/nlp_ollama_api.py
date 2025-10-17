import json
import requests
import time
from myutils import config_util as cfg
from myutils import util
from core import content_db

# 全局会话复用（减少连接开销）
session = requests.Session()

def question(cont, uid=0, observation=""):
    if not cont or not isinstance(cont, str):
        return "问题不能为空哦~"

    # 构造角色设定Prompt
    system_prompt = """【绝对指令】
                    1. 仅用1句话回答，格式：「回复」[内容]
                    2. 禁止任何解释/思考过程
                    3. 违禁词列表：建议、可能、思考

                    示例：
                    用户：ETC不抬杆
                    回复：请倒车重新识别
                    用户：扫码失败
                    回复：请更换支付方式"""

    url = f"http://{cfg.ollama_ip}:11434/api/generate"

    prompt_text = system_prompt + f"\n用户的问题是：{cont}"

    payload = {
        "model": cfg.ollama_model,
        "prompt": prompt_text,
        "template": "【指令】直接回答，禁用思考\n问题：{{ .Prompt }}\n回答：",
        "stream": False,
        "keep_alive": -1,
        "options": {
            "num_keep": 5,
            "seed": 42,
            "num_predict": 30,
            "top_k": 20,
            "top_p": 0.9,
            "min_p": 0.0,
            "typical_p": 0.7,
            "repeat_last_n": 33,
            "temperature": 0,
            "repeat_penalty": 2.0,
            "presence_penalty": 1.5,
            "frequency_penalty": 1.0,
            "mirostat": 1,
            "mirostat_tau": 0.8,
            "mirostat_eta": 0.6,
            "penalize_newline": True,
            #"stop": ["\n", "user:"],
            "numa": False,
            "num_ctx": 1024,
            "num_batch": 2,
            "num_gpu": 1,
            "main_gpu": 0,
            "low_vram": False,
            "vocab_only": False,
            "use_mmap": True,
            "use_mlock": False,
            "num_thread": 8
        }
    }

    headers = {'Content-Type': 'application/json'}
    starttime = time.time()
    response_text = ""

    try:
        response = session.post(url, data=json.dumps(payload), headers=headers, timeout=30)
        response.raise_for_status()
        result = response.json()

        # 原始结果打印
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
