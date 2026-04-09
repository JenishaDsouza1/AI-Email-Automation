import os
import html
import re
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai 

# --- LangChain Imports ---
from langchain_community.agent_toolkits import GmailToolkit
from langchain_community.tools.gmail.utils import (
    build_resource_service,
    get_gmail_credentials,
)
from langchain_community.tools.gmail.send_message import GmailSendMessage

app = Flask(__name__)
CORS(app)
load_dotenv()


def text_to_html_email_body(text: str) -> str:
    """Convert plain text to HTML while preserving paragraphs and line breaks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    escaped = html.escape(normalized)
    paragraphs = re.split(r"\n\s*\n", escaped)

    html_paragraphs = []
    for paragraph in paragraphs:
        line_breaks_preserved = paragraph.replace("\n", "<br>")
        html_paragraphs.append(f"<p>{line_breaks_preserved}</p>")

    return "\n".join(html_paragraphs) if html_paragraphs else "<p></p>"

# --- Configuration ---
# Load the Gemini API key from the environment so secrets are not committed.
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

# --- LangChain Gmail Setup ---
# This looks for the credentials.json you downloaded from Google Cloud.
# It will generate a token.json file after your first successful login.
try:
    credentials = get_gmail_credentials(
        token_file="token.json",
        scopes=["https://mail.google.com/"],
        client_secrets_file="credentials.json",
    )
    api_resource = build_resource_service(credentials=credentials)
    toolkit = GmailToolkit(api_resource=api_resource)
    
    # Extract the specific tool for sending emails
    send_mail_tool = GmailSendMessage(api_resource=api_resource)
except Exception as e:
    print(f"Warning: Gmail Toolkit failed to initialize. Check credentials.json. Error: {e}")

# --- Routes ---
@app.route('/')
def home():
    try:
        return send_file('frontend.html')
    except FileNotFoundError:
        return "frontend.html not found.", 404

@app.route('/generate-email', methods=['POST'])
def generate_email():
    try:
        if client is None:
            return jsonify({"error": "GEMINI_API_KEY is not set."}), 500

        data = request.get_json()
        sender_name = data.get("sender_name")
        receiver_name = data.get("receiver_name")
        receiver_email = data.get("receiver_email")
        content = data.get("content")

        if not all([sender_name, receiver_name, receiver_email, content]):
            return jsonify({"error": "All fields are required"}), 400

        prompt = f"""
        Write a professional email.
        From: {sender_name}
        To: {receiver_name}
        Purpose: {content}
        
        Format your response exactly like this:
        Subject: [Your Subject Here]
        Body:
        [Your Email Body Here]
        """

        response = client.models.generate_content(
            model=("gemini-2.5-flash-lite"),
            contents=prompt
        )
        
        text = response.text
        subject = text.split("Subject:")[1].split("Body:")[0].strip() if "Subject:" in text else "New Email"
        body = text.split("Body:")[1].strip() if "Body:" in text else text

        return jsonify({
            "subject": subject,
            "body": body
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/send-email', methods=['POST'])
def handle_send_email():
    try:
        data = request.get_json()
        to_email = data.get("receiver_email")
        subject = data.get("subject")
        body = data.get("body")

        if not all([to_email, subject, body]):
            return jsonify({"error": "Missing email details"}), 400

        if "send_mail_tool" not in globals():
            return jsonify({"error": "Gmail service is not initialized. Check credentials.json and token.json."}), 500

        formatted_body = text_to_html_email_body(body)

        # --- Using LangChain to Send the Email ---
        # We pass the arguments to the LangChain tool as a dictionary
        result = send_mail_tool.invoke({
            "to": [to_email],
            "subject": subject,
            "message": formatted_body
        })

        return jsonify({"success": "Email sent via LangChain!", "details": result})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)