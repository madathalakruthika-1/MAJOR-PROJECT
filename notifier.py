import time
from twilio.rest import Client
import streamlit as st

class Notifier:
    def __init__(self, account_sid, auth_token, from_number, to_number):
        self.account_sid = account_sid
        self.auth_token = auth_token
        self.from_number = from_number
        self.to_number = to_number
        self.client = None
        
        self.last_weapon_alert_time = 0
        self.weapon_cooldown_seconds = 300 # 5 minutes cooldown
        
        self.last_crowd_update_time = time.time()
        self.crowd_update_interval_seconds = 60 # 60 seconds for testing (can be changed to 7200 for 2 hours)
        self.is_first_update = True # Flag to trigger the very first update quickly
        
        if self.account_sid and self.auth_token:
            try:
                self.client = Client(self.account_sid, self.auth_token)
            except Exception as e:
                st.sidebar.error(f"Failed to initialize Twilio client: {e}")
        else:
            st.sidebar.warning("Twilio credentials not fully provided. SMS alerts are disabled.")

    def send_sms(self, body):
        if not self.client or not self.from_number or not self.to_number:
            return False
            
        try:
            message = self.client.messages.create(
                body=body,
                from_=self.from_number,
                to=self.to_number
            )
            return True
        except Exception as e:
            print(f"Error sending SMS: {e}")
            return False

    def check_and_send_crowd_update(self, current_count):
        current_time = time.time()
        
        # Determine current interval (10 seconds for the first time, then normal interval)
        current_interval = 10 if self.is_first_update else self.crowd_update_interval_seconds
        
        if current_time - self.last_crowd_update_time >= current_interval:
            message = f"Status Update: Current crowd size is {current_count} people."
            success = self.send_sms(message)
            self.last_crowd_update_time = current_time
            if success:
                self.is_first_update = False # Switch to normal 60s interval
                return f"Sent crowd update SMS: {current_count} people."
        return None

    def check_and_send_weapon_alert(self):
        current_time = time.time()
        if current_time - self.last_weapon_alert_time >= self.weapon_cooldown_seconds:
            message = "ALERT: Weapon detected on camera feed!"
            success = self.send_sms(message)
            self.last_weapon_alert_time = current_time
            if success:
                return "Sent weapon alert SMS!"
        return None
