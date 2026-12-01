import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# ── Replace these with your real Gmail later ──
SENDER_EMAIL    = "dummy@gmail.com"
SENDER_PASSWORD = "your_app_password_here"

def send_interview_email(candidate_name, candidate_email, job_domain, score):
    subject = f"Interview Invitation — {job_domain} Role"

    body = f"""
Dear {candidate_name},

Congratulations! 🎉

We are pleased to inform you that your resume has been shortlisted
for the {job_domain} position at our company.

Your profile matched our requirements with a score of {score}%.

Our HR team will contact you shortly with further details regarding
the interview schedule.

Please keep your phone and email accessible.

Best regards,
HR Team
AI Resume Screener System
    """

    msg = MIMEMultipart()
    msg["From"]    = SENDER_EMAIL
    msg["To"]      = candidate_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, candidate_email, msg.as_string())
        server.quit()
        return True, "Email sent successfully!"
    except Exception as e:
        return False, f"Email failed: {str(e)}"

def send_rejection_email(candidate_name, candidate_email, job_domain):
    subject = f"Application Update — {job_domain} Role"

    body = f"""
Dear {candidate_name},

Thank you for applying for the {job_domain} position.

After careful review, we regret to inform you that your profile
does not match our current requirements.

We encourage you to keep updating your skills and apply again
for future opportunities.

We wish you all the best in your career journey.

Best regards,
HR Team
AI Resume Screener System
    """

    msg = MIMEMultipart()
    msg["From"]    = SENDER_EMAIL
    msg["To"]      = candidate_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, candidate_email, msg.as_string())
        server.quit()
        return True, "Email sent successfully!"
    except Exception as e:
        return False, f"Email failed: {str(e)}"