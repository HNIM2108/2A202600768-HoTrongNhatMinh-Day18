import os
from openai import OpenAI
from dotenv import load_dotenv

# 1. Load cấu hình từ file .env
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

print("--- THÔNG TIN CẤU HÌNH ---")
print(f"API Key: {api_key[:12]}... (độ dài: {len(api_key) if api_key else 0})")
print(f"Base URL: {base_url}")
print("--------------------------\n")

# 2. Khởi tạo OpenAI Client trỏ qua AntcoAI Gateway
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

print("⏳ Đang gửi request test đến AntcoAI Gateway bằng gpt-4o-mini...")

try:
    # 3. Gọi thử API với model gpt-4o-mini
    response = client.chat.completions.create(
        model="gemini-3.1-flash-lite",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Xin chào! Nếu bạn nhận được tin nhắn này, hãy phản hồi: 'Kết nối AntcoAI thành công!'"}
        ],
        temperature=0.0
    )
    
    # 4. In kết quả phản hồi từ LLM
    print("\n✅ KẾT QUẢ TEST:")
    print(response.choices[0].message.content)
    
except Exception as e:
    print("\n❌ LỖI KẾT NỐI:")
    print(str(e))
    print("\nHướng dẫn sửa lỗi:")
    print("- Nếu lỗi 401: Kiểm tra lại OPENAI_API_KEY trong file .env xem đã chính xác chưa.")
    print("- Nếu lỗi Connection hoặc 404: Kiểm tra lại URL OPENAI_BASE_URL xem đã đúng chuẩn Antco cung cấp chưa (ví dụ có thiếu đuôi /v1 không).")