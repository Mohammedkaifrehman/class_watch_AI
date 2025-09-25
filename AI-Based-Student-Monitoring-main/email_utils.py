"""
Email utilities for AI-Based Student Monitoring System
"""
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class EmailService:
    """Handles email operations for attendance alerts."""

    def __init__(self):
        self.from_email = os.getenv('EMAIL_USER', '')
        self.password = os.getenv('EMAIL_PASSWORD', '')

    def is_configured(self) -> bool:
        """Check if email service is properly configured."""
        return bool(self.from_email and self.password and '@gmail.com' in self.from_email)

    def send_email(self, to_email: str, subject: str, message: str) -> Tuple[bool, str]:
        """
        Send an email with improved error handling and logging.

        Args:
            to_email: Recipient email address
            subject: Email subject
            message: Email body content

        Returns:
            Tuple of (success: bool, error_message: str)
        """
        if not self.is_configured():
            error_msg = "Email service not configured. Please set EMAIL_USER and EMAIL_PASSWORD environment variables."
            logger.warning(error_msg)
            return False, error_msg

        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.from_email
            msg['To'] = to_email
            msg['Subject'] = subject
            msg.attach(MIMEText(message, 'plain'))

            # Connect and send
            server = smtplib.SMTP('smtp.gmail.com', 587)
            server.starttls()
            server.login(self.from_email, self.password)
            server.sendmail(self.from_email, to_email, msg.as_string())
            server.quit()

            logger.info(f"Email sent successfully to {to_email}")
            return True, ""

        except smtplib.SMTPAuthenticationError:
            error_msg = "Email authentication failed. Please check your credentials."
            logger.error(error_msg)
            return False, error_msg
        except smtplib.SMTPConnectError:
            error_msg = "Failed to connect to email server."
            logger.error(error_msg)
            return False, error_msg
        except Exception as e:
            error_msg = f"Unexpected error sending email: {str(e)}"
            logger.error(error_msg)
            return False, error_msg

    def send_attendance_alert(self, to_email: str, student_name: str, is_parent: bool = False) -> Tuple[bool, str]:
        """
        Send attendance alert email to student or parent.

        Args:
            to_email: Recipient email
            student_name: Name of the student
            is_parent: Whether this is being sent to parent

        Returns:
            Tuple of (success: bool, error_message: str)
        """
        recipient = "Parent" if is_parent else student_name
        subject = 'Low Attendance Alert'

        if is_parent:
            message = f"""Dear Parent,

Your ward {student_name}'s attendance percentage is below 75%.

Please ensure that your ward attends all classes regularly.

Thanks & Regards,
APSIT (AI-Based Student Monitoring System)"""
        else:
            message = f"""Dear {student_name},

Your attendance percentage is below 75%.

Please make sure to attend all classes regularly to maintain good academic standing.

Thanks & Regards,
APSIT (AI-Based Student Monitoring System)"""

        return self.send_email(to_email, subject, message)

# Global email service instance
email_service = EmailService()

def send_low_attendance_alert(to_email: str, student_name: str, is_parent: bool = False) -> Tuple[bool, str]:
    """Convenience function to send low attendance alerts."""
    return email_service.send_attendance_alert(to_email, student_name, is_parent)
