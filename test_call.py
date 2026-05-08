# test_call.py
from twilio.rest import Client
from app.core.config import get_settings

settings = get_settings()

client = Client(settings.TWILIO_ACCOUNT_SID, settings.TWILIO_AUTH_TOKEN)

call = client.calls.create(
    to="+923075298122",        # your personal Jazz number here
    from_=settings.TWILIO_PHONE_NUMBER,
    url="https://numerate-same-grub.ngrok-free.dev/twilio/voice"
)

print(f"Call started! SID: {call.sid}")
print("Pick up your phone now!")