import requests

queries = [
    "What are the departments in TEC?",
    "What is the fee structure for CSE?",
    "Tell me about hostel timings",
    "Who is the chairman?",
    "Which companies visit for placements?",
]

for q in queries:
    r = requests.post("http://127.0.0.1:8000/ask", json={"question": q})
    ans = r.json().get("answer", "")[:250]
    print(f"Q: {q}")
    print(f"A: {ans}")
    print("---")
