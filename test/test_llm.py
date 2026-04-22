import time

from agents.llm import call_llm

if __name__ == "__main__":
    start = time.time()

    result = call_llm("你好")

    end = time.time()

    print("结果：")
    print(result)
    print(f"耗时: {end - start:.2f} 秒")