"""
Sample Dataset Generator
Creates a realistic phishing vs. legitimate email dataset for testing and training.
"""

import csv
import random
import os

random.seed(42)

PHISHING_EMAILS = [
    {
        "subject": "URGENT: Your account has been suspended",
        "sender": "security@paypa1-alerts.com",
        "email_text": "Dear Customer, Your PayPal account has been temporarily suspended due to unusual activity. Click here immediately to verify your identity: http://bit.ly/paypal-verify. Failure to act within 24 hours will result in permanent account closure. Update your information now!",
        "url": "http://bit.ly/paypal-verify",
        "label": "phishing"
    },
    {
        "subject": "Action Required: Verify Your Bank Account",
        "sender": "noreply@chase-bank-secure.tk",
        "email_text": "Your Chase bank account has been LOCKED due to multiple failed login attempts. To reactivate your account and prevent permanent closure, please confirm your identity by clicking the secure link below: http://192.168.1.1/chase/verify. Your session expires in 2 hours!",
        "url": "http://192.168.1.1/chase/verify",
        "label": "phishing"
    },
    {
        "subject": "You've won a $1000 Amazon Gift Card!",
        "sender": "prizes@amazon-rewards-giveaway.ml",
        "email_text": "CONGRATULATIONS!!! You have been selected as our lucky winner! Claim your $1,000 Amazon Gift Card NOW before it expires! Limited time offer - only 3 remaining! Click here to claim: http://tinyurl.com/amzn-prize-claim. Act NOW!!!",
        "url": "http://tinyurl.com/amzn-prize-claim",
        "label": "phishing"
    },
    {
        "subject": "Password Reset Required - Security Alert",
        "sender": "security@microsoft-support.gq",
        "email_text": "We detected suspicious login to your Microsoft account from an unknown device. Reset your password immediately to secure your account: http://ow.ly/msft-reset. If you don't reset within 1 hour, your account will be permanently disabled. Verify your identity now!",
        "url": "http://ow.ly/msft-reset",
        "label": "phishing"
    },
    {
        "subject": "IRS Tax Refund Notification - Claim Your $3,847",
        "sender": "refunds@irs-gov-tax-return.cf",
        "email_text": "The Internal Revenue Service has calculated your tax refund of $3,847.00. To receive your refund, you must verify your Social Security Number and bank account details. Submit your information at: http://bit.ly/irs-refund-2024. Deadline: 48 hours. Failure to claim results in forfeiture.",
        "url": "http://bit.ly/irs-refund-2024",
        "label": "phishing"
    },
    {
        "subject": "Your Apple ID has been compromised",
        "sender": "apple.support@id-apple-security.tk",
        "email_text": "Your Apple ID was used to sign in on a new device in Russia. If this wasn't you, your account may be compromised. Immediately verify your Apple ID and password: http://is.gd/apple-id-verify to prevent unauthorized access to iCloud, App Store, and other Apple services.",
        "url": "http://is.gd/apple-id-verify",
        "label": "phishing"
    },
    {
        "subject": "Netflix Payment Failed - Update Billing Now",
        "sender": "billing@netflix-payment-alert.xyz",
        "email_text": "Your Netflix subscription payment has failed. To continue enjoying unlimited streaming, please update your billing information within 24 hours or your account will be suspended: http://goo.gl/netflix-billing-update. Don't let your membership expire!",
        "url": "http://goo.gl/netflix-billing-update",
        "label": "phishing"
    },
    {
        "subject": "FINAL WARNING: Account Termination Notice",
        "sender": "admin@gmail-account-security.top",
        "email_text": "FINAL WARNING - Your Gmail account will be PERMANENTLY DELETED in 12 hours due to violation of terms of service. To prevent deletion, verify your account credentials NOW: http://cutt.ly/gmail-verify-urgent. THIS IS YOUR LAST CHANCE! Do not ignore this email!!!",
        "url": "http://cutt.ly/gmail-verify-urgent",
        "label": "phishing"
    },
    {
        "subject": "Wire Transfer Confirmation Required",
        "sender": "cfo@company-finance.cc",
        "email_text": "Hi, I need you to process an urgent wire transfer of $45,000 to our new vendor. This is time-sensitive and must be completed by end of business today. Please do not discuss with anyone as this is a confidential transaction. Send to: Bank Account 9821847362. Confirm when done.",
        "url": "",
        "label": "phishing"
    },
    {
        "subject": "Your DHL Package is On Hold - Customs Fee Required",
        "sender": "tracking@dhl-customs-clearance.pw",
        "email_text": "Your DHL shipment #DHL847362 is currently held at customs. A customs clearance fee of $4.99 is required to release your package. Pay now to avoid return: http://short.link/dhl-pay-fee. Package will be returned after 3 days if fee is not paid.",
        "url": "http://short.link/dhl-pay-fee",
        "label": "phishing"
    },
]

LEGITIMATE_EMAILS = [
    {
        "subject": "Your monthly statement is ready",
        "sender": "statements@chase.com",
        "email_text": "Hello John, Your Chase credit card statement for the period ending May 31 is now available. You can view your statement by logging in to your Chase account at chase.com. Your minimum payment of $25.00 is due by June 20. Thank you for being a valued Chase customer.",
        "url": "https://www.chase.com",
        "label": "safe"
    },
    {
        "subject": "Meeting reminder: Team standup at 10 AM",
        "sender": "calendar@company.com",
        "email_text": "This is a reminder that your Team Standup meeting is scheduled for tomorrow at 10:00 AM in Conference Room B. Agenda: Sprint review, blockers, planning for next week. Please come prepared with your status update. Meeting link: https://zoom.us/j/123456789",
        "url": "https://zoom.us/j/123456789",
        "label": "safe"
    },
    {
        "subject": "Your order has been shipped - Order #12847",
        "sender": "orders@amazon.com",
        "email_text": "Hello, Your Amazon order #112-8473627-1234567 has been shipped and is on its way! Estimated delivery: Thursday, June 20. You can track your package at https://www.amazon.com/orders. Items shipped: 1x Wireless Headphones. Thank you for shopping with Amazon.",
        "url": "https://www.amazon.com/orders",
        "label": "safe"
    },
    {
        "subject": "Welcome to our newsletter",
        "sender": "newsletter@medium.com",
        "email_text": "Welcome to the Medium Daily Digest! You're now subscribed to receive our top stories every morning. Today's highlights include articles on software engineering, machine learning, and productivity. Visit https://medium.com to read the full articles. You can unsubscribe at any time.",
        "url": "https://medium.com",
        "label": "safe"
    },
    {
        "subject": "Password changed successfully",
        "sender": "security@github.com",
        "email_text": "Hi there, Your GitHub password was successfully changed on June 15, 2024 at 2:30 PM UTC. If you made this change, no further action is needed. If you did not change your password, please visit https://github.com/settings/security immediately to secure your account.",
        "url": "https://github.com/settings/security",
        "label": "safe"
    },
    {
        "subject": "Invoice #INV-2024-0892 from Acme Corp",
        "sender": "billing@acmecorp.com",
        "email_text": "Dear Finance Team, Please find attached invoice #INV-2024-0892 for consulting services rendered in May 2024. Amount due: $2,500.00. Payment is due within 30 days. Please remit payment to the bank details on the invoice. Contact us at billing@acmecorp.com for any questions.",
        "url": "",
        "label": "safe"
    },
    {
        "subject": "Your flight is confirmed - Booking REF: AB1234",
        "sender": "bookings@delta.com",
        "email_text": "Your flight booking is confirmed! Flight DL 1234, New York JFK to Los Angeles LAX, departing June 25 at 8:00 AM. Booking reference: AB1234. Check-in opens 24 hours before departure. Manage your booking at https://www.delta.com/mybooking. Have a great flight!",
        "url": "https://www.delta.com/mybooking",
        "label": "safe"
    },
    {
        "subject": "New comment on your GitHub pull request",
        "sender": "noreply@github.com",
        "email_text": "Sarah Johnson commented on your pull request #247 'Add user authentication module' in project phishing-detector. Comment: 'Great implementation! Left a few minor suggestions on the password hashing function. Overall looks good to merge.' View the discussion at https://github.com/team/phishing-detector/pull/247",
        "url": "https://github.com/team/phishing-detector/pull/247",
        "label": "safe"
    },
    {
        "subject": "Your subscription renewal confirmation",
        "sender": "receipts@spotify.com",
        "email_text": "Hi, your Spotify Premium subscription has been renewed for another month. Amount charged: $9.99 to your Visa card ending in 4567. Next renewal date: July 15, 2024. To manage your subscription, visit https://www.spotify.com/account. Thank you for your continued support.",
        "url": "https://www.spotify.com/account",
        "label": "safe"
    },
    {
        "subject": "Quarterly performance review scheduled",
        "sender": "hr@yourcompany.com",
        "email_text": "Dear Team Member, Your quarterly performance review has been scheduled for June 28 at 3:00 PM with your manager, Robert Chen. Please prepare a self-assessment using the template in the shared drive at https://drive.google.com/company/review-template. This session is an opportunity to discuss your achievements, goals, and career development.",
        "url": "https://drive.google.com/company/review-template",
        "label": "safe"
    },
]

# Expand dataset by generating variations
def augment_phishing(base: dict, idx: int) -> dict:
    urgency = ["URGENT", "IMMEDIATE ACTION", "WARNING", "CRITICAL ALERT", "FINAL NOTICE"]
    return {
        "subject": f"{random.choice(urgency)}: {base['subject']}",
        "sender": base["sender"],
        "email_text": base["email_text"] + f" Reference ID: PHI{idx:05d}",
        "url": base["url"],
        "label": "phishing"
    }

def augment_legit(base: dict, idx: int) -> dict:
    return {
        "subject": base["subject"],
        "sender": base["sender"],
        "email_text": base["email_text"] + f" Thank you. Reference: {idx:06d}",
        "url": base["url"],
        "label": "safe"
    }


def generate_dataset(output_path: str = "data/sample/emails_dataset.csv", n_each: int = 200):
    """Generate a sample dataset with n_each examples per class."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rows = []

    # Base examples
    rows.extend(PHISHING_EMAILS)
    rows.extend(LEGITIMATE_EMAILS)

    # Augmented examples
    for i in range(n_each):
        base_phish = PHISHING_EMAILS[i % len(PHISHING_EMAILS)]
        base_legit = LEGITIMATE_EMAILS[i % len(LEGITIMATE_EMAILS)]
        rows.append(augment_phishing(base_phish, i))
        rows.append(augment_legit(base_legit, i))

    random.shuffle(rows)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "sender", "email_text", "url", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Dataset generated: {len(rows)} emails → {output_path}")
    phish_count = sum(1 for r in rows if r["label"] == "phishing")
    legit_count = len(rows) - phish_count
    print(f"  Phishing: {phish_count} | Legitimate: {legit_count}")
    return output_path


if __name__ == "__main__":
    generate_dataset()
