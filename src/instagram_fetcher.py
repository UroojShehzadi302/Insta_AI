"""Fetch public Instagram profile information using Instaloader.

Optional authenticated session:
    Set IG_USERNAME to the Instagram username whose Instaloader session was
    created locally with ``instaloader --login YOUR_USERNAME``.

The session file is loaded from Instaloader's normal config directory. The
password is never stored in this project or requested by the Flask website.
"""

import os
import time
from urllib.parse import urlparse

import instaloader


# Keep one Instaloader instance for the lifetime of the Flask process. Creating
# a fresh context for every profile request loses Instaloader's rate accounting.
CACHE_DURATION = 600
RATE_LIMIT_COOLDOWN = 15 * 60
_profile_cache = {}
_loader = None
_loader_username = None
_rate_limited_until = 0.0


class FetchError(Exception):
    """Raised when an Instagram profile cannot be fetched."""


def normalize_username(value):
    """Accept username, @username, or Instagram profile URL."""
    if not value or not str(value).strip():
        raise FetchError("Please enter an Instagram username or URL.")

    value = str(value).strip()

    if "instagram.com" in value.lower():
        if "://" not in value:
            value = "https://" + value

        parsed = urlparse(value)
        parts = parsed.path.strip("/").split("/")
        if not parts or not parts[0]:
            raise FetchError("Invalid Instagram profile URL.")
        username = parts[0]
    else:
        username = value.lstrip("@").strip()

    if not username or "/" in username or " " in username:
        raise FetchError("Invalid Instagram username.")

    return username


def _get_loader():
    """Return the shared Instaloader context, optionally loading a saved session."""
    global _loader, _loader_username

    configured_username = os.getenv("IG_USERNAME", "").strip()
    if _loader is not None and _loader_username == configured_username:
        return _loader

    loader = instaloader.Instaloader(
        quiet=True,
        download_pictures=False,
        download_videos=False,
        download_video_thumbnails=False,
        download_geotags=False,
        download_comments=False,
        save_metadata=False,
        max_connection_attempts=1,
    )

    if configured_username:
        try:
            loader.load_session_from_file(configured_username)
            print(f"Instaloader session loaded for @{configured_username}.")
        except FileNotFoundError:
            print(
                "No saved Instaloader session found for IG_USERNAME; "
                "continuing with anonymous access."
            )
        except instaloader.exceptions.InstaloaderException as error:
            print(f"Could not load Instaloader session: {error}")

    _loader = loader
    _loader_username = configured_username
    return _loader


def fetch_profile(value):
    """Fetch public profile details and return the fields used by the model."""
    global _rate_limited_until

    username = normalize_username(value)
    cache_key = username.lower()

    cached = _profile_cache.get(cache_key)
    if cached:
        saved_time, profile_data = cached
        if time.time() - saved_time < CACHE_DURATION:
            print("Using cached profile data.")
            return profile_data.copy()
        del _profile_cache[cache_key]

    if time.time() < _rate_limited_until:
        remaining = int(_rate_limited_until - time.time())
        minutes = max(1, (remaining + 59) // 60)
        raise FetchError(
            "Instagram recently rate-limited profile requests (HTTP 429). "
            f"Please wait about {minutes} minute(s) before trying again, or "
            "use Manual Analysis."
        )

    try:
        loader = _get_loader()
        profile = instaloader.Profile.from_username(loader.context, username)

        profile_data = {
            "username": profile.username,
            "full_name": profile.full_name or "",
            "bio": profile.biography or "",
            "external_url": profile.external_url or "",
            "profile_pic_url": profile.profile_pic_url,
            "has_profile_pic": bool(profile.profile_pic_url),
            "is_private": bool(profile.is_private),
            "posts": int(profile.mediacount),
            "followers": int(profile.followers),
            "following": int(profile.followees),
        }

        _profile_cache[cache_key] = (time.time(), profile_data.copy())
        return profile_data

    except (instaloader.exceptions.InstaloaderException,
            instaloader.exceptions.AbortDownloadException) as error:
        error_text = str(error)
        if "feedback_required" in error_text:
            message = (
                "Instagram has temporarily blocked automated lookups for the login account "
                "(feedback_required). Try again in about 24 hours, or use Manual Analysis."
            )
        elif "429" in error_text or "Too Many Requests" in error_text:
            _rate_limited_until = time.time() + RATE_LIMIT_COOLDOWN
            message = (
                f"Instagram is temporarily rate-limiting requests for @{username} "
                "(HTTP 429). The app will pause further automatic fetch attempts "
                "for 15 minutes. Please try later or use Manual Analysis."
            )
        elif "login" in error_text.lower() or "401" in error_text:
            message = (
                f"Instagram requires an authenticated session to fetch @{username}. "
                "Set up your own Instaloader session, or use Manual Analysis."
            )
        else:
            message = (
                f"Could not fetch @{username}. Instagram may have restricted access, "
                f"or the profile may not exist. Details: {error}"
            )
        raise FetchError(message) from error

    except Exception as error:
        raise FetchError(
            f"Unexpected error while fetching @{username}: {error}"
        ) from error


def clear_cache():
    """Clear cached profile data and reset the in-process rate-limit pause."""
    global _rate_limited_until
    _profile_cache.clear()
    _rate_limited_until = 0.0
