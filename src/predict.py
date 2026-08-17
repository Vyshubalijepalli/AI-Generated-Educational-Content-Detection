import joblib

# Load saved models
text_model = joblib.load("models/text_model.pkl")
text_vectorizer = joblib.load("models/text_vectorizer.pkl")

code_model = joblib.load("models/code_model.pkl")
code_vectorizer = joblib.load("models/code_vectorizer.pkl")


def predict_text(user_input):
    vec = text_vectorizer.transform([user_input])
    prob_ai = text_model.predict_proba(vec)[0][1]
    prob_human = 1 - prob_ai
    return prob_ai, prob_human


def predict_code(user_input):
    vec = code_vectorizer.transform([user_input])
    prob_ai = code_model.predict_proba(vec)[0][1]
    prob_human = 1 - prob_ai
    return prob_ai, prob_human


if __name__ == "__main__":
    print("Choose Input Type:")
    print("1. Text")
    print("2. Python Code")

    choice = input("Enter choice (1/2): ")

    user_input = input("\nPaste your input here:\n")

    if choice == "1":
        ai, human = predict_text(user_input)
    elif choice == "2":
        ai, human = predict_code(user_input)
    else:
        print("Invalid choice!")
        exit()

    print("\n--- Result ---")
    print(f"AI Generated: {ai*100:.2f}%")
    print(f"Human Written: {human*100:.2f}%")

    if ai > human:
        print("Final: AI Generated 🤖")
    else:
        print("Final: Human Written 👤")