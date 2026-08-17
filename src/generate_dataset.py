import pandas as pd
import random

# ---------------- TEXT DATA ----------------
human_text_samples = [
    "I went to college today and attended my classes.",
    "This movie was emotional and the acting was great.",
    "I feel tired because I studied all night for my exam.",
    "My favorite food is biryani and I enjoy eating it on weekends.",
    "Yesterday I visited my grandparents and had a nice time.",
    "Hard work and consistency are important for success.",
    "I like listening to music while traveling.",
    "The weather is very hot today, so I stayed indoors.",
    "My friend helped me with my assignment.",
    "Learning programming takes time and practice."
    "I fear not the man who has practiced 10000 kicks once, but i fear the man who has practiced one kick 10000 times."
]

ai_text_samples = [
    "In contemporary society, technological advancements have significantly influenced human behavior.",
    "This essay provides a comprehensive overview of the topic with structured reasoning and analysis.",
    "The concept can be understood through multiple perspectives, including social and economic factors.",
    "Artificial intelligence has revolutionized modern industries through automation and optimization.",
    "In conclusion, the evidence strongly suggests a positive correlation between innovation and growth.",
    "The discussion highlights key arguments and explores relevant examples in detail.",
    "Overall, this topic is crucial for understanding future developments in the global ecosystem.",
    "The following explanation outlines the major points in a logical and coherent manner.",
    "It is important to consider both advantages and disadvantages before drawing conclusions.",
    "This response aims to provide an informative and balanced analysis."
]

text_rows = []
for _ in range(200):
    if random.random() < 0.5:
        text_rows.append([random.choice(human_text_samples), 0])
    else:
        text_rows.append([random.choice(ai_text_samples), 1])

text_df = pd.DataFrame(text_rows, columns=["content", "label"])
text_df.to_csv("datasets/text_data.csv", index=False)


# ---------------- CODE DATA ----------------
human_code_samples = [
    'print("Hello World")',
    'a = int(input("Enter a number: "))\nprint(a*a)',
    'nums = [1,2,3,4]\nfor i in nums:\n    print(i)',
    'def add(a,b):\n    return a+b',
    'n = 5\nfact = 1\nfor i in range(1,n+1):\n    fact *= i\nprint(fact)',
    's = "python"\nprint(s[::-1])',
    'def is_even(n):\n    if n%2==0:\n        return True\n    return False',
    'arr = [10,20,30]\nprint(sum(arr))',
    'x = 10\ny = 20\nprint(x+y)',
    'def greet(name):\n    print("Hello", name)'
    'a=10 b=20 c=a+b print(c)'
]

ai_code_samples = [
    'def fibonacci(n):\n    """Returns Fibonacci sequence up to n terms."""\n    seq = [0, 1]\n    while len(seq) < n:\n        seq.append(seq[-1] + seq[-2])\n    return seq[:n]',
    'def is_prime(num):\n    if num <= 1:\n        return False\n    for i in range(2, int(num**0.5)+1):\n        if num % i == 0:\n            return False\n    return True',
    'def factorial(n):\n    return 1 if n == 0 else n * factorial(n-1)',
    'def reverse_string(s: str) -> str:\n    return s[::-1]',
    'def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n-i-1):\n            if arr[j] > arr[j+1]:\n                arr[j], arr[j+1] = arr[j+1], arr[j]\n    return arr',
    'def count_words(text):\n    words = text.split()\n    return len(words)',
    'def find_max(arr):\n    return max(arr)',
    'def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a',
    'def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr)//2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] < right[j]:\n            result.append(left[i])\n            i += 1\n        else:\n            result.append(right[j])\n            j += 1\n    result.extend(left[i:])\n    result.extend(right[j:])\n    return result',
    'def binary_search(arr, target):\n    low, high = 0, len(arr)-1\n    while low <= high:\n        mid = (low + high)//2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1'
]

code_rows = []
for _ in range(200):
    if random.random() < 0.5:
        code_rows.append([random.choice(human_code_samples), 0])
    else:
        code_rows.append([random.choice(ai_code_samples), 1])

code_df = pd.DataFrame(code_rows, columns=["content", "label"])
code_df.to_csv("datasets/code_data.csv", index=False)

print("Datasets generated successfully!")