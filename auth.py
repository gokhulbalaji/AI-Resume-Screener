# Simple user store — no database needed for now
USERS = {
    "hr@company.com": {"password": "hr123", "role": "hr"},
    "candidate1@gmail.com": {"password": "cand123", "role": "candidate"},
}

def login(email, password):
    user = USERS.get(email)
    if user and user["password"] == password:
        return {"email": email, "role": user["role"]}
    return None

def register_candidate(email, password):
    if email in USERS:
        return False, "Email already registered!"
    USERS[email] = {"password": password, "role": "candidate"}
    return True, "Registered successfully!"