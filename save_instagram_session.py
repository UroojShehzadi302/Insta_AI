"""Save an Instaloader session from the browser's Instagram login.

Use this when "instaloader --login" keeps saying "Checkpoint required".

1. Log in to instagram.com in your browser with the DUMMY account.
2. Press F12 -> Application tab -> Cookies -> https://www.instagram.com
3. Copy the Value of "sessionid" (and "csrftoken").
4. Run:  python save_instagram_session.py   and paste them when asked.

The values are hidden while you paste and are NOT saved in this project.
Never share them with anyone: they work like your password.
"""

import getpass
import os

import instaloader

username = os.getenv("IG_USERNAME") or input("Dummy Instagram username: ").strip()
sessionid = getpass.getpass("Paste sessionid (hidden): ").strip()
csrftoken = getpass.getpass("Paste csrftoken (hidden, press Enter to skip): ").strip()

cookies = {"sessionid": sessionid}
if csrftoken:
    cookies["csrftoken"] = csrftoken

loader = instaloader.Instaloader(quiet=True, max_connection_attempts=1)
loader.load_session(username, cookies)

# Test the session the same way the website uses it: fetch one public profile.
try:
    profile = instaloader.Profile.from_username(loader.context, "instagram")
    print(f"Test lookup worked: @instagram has {profile.followers} followers.")
except (instaloader.exceptions.InstaloaderException,
        instaloader.exceptions.AbortDownloadException) as error:
    print(f"Test lookup failed: {error}")
    if "feedback_required" in str(error):
        print("Instagram has temporarily blocked automated lookups for this account.")
        print("Wait about 24 hours, use the account normally in the app, then run this once more.")
    print("The session was NOT saved.")
else:
    loader.save_session_to_file()
    print(f"Session saved for @{username}. Now run: python run.py")
