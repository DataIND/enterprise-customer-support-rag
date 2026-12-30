# Acme Cloud: Account Access and Security

## Resetting a password

Click **Forgot password** on the sign-in page and enter your work email. The reset link
is valid for 30 minutes and can be used once. If the email does not arrive within five
minutes, check your spam folder or ask a workspace admin to resend it.

Workspaces that sign in with SSO cannot reset passwords in Acme Cloud. Reset the
password with your identity provider instead.

## Two-factor authentication (2FA)

All Pro and Enterprise workspaces can require 2FA with an authenticator app or a
hardware security key.

If you lose access to your 2FA device:

1. Use one of the ten backup codes you saved when you turned on 2FA.
2. If you have no backup codes, ask a workspace admin to reset 2FA for your account from
   **Admin → Members**.
3. If you are the only admin, contact support from your account email. Support verifies
   your identity and resets 2FA within one business day.

## Single sign-on

SAML single sign-on with Okta, Microsoft Entra ID or Google Workspace is available on the
Enterprise plan. SCIM provisioning keeps users and groups in sync with your identity
provider.

## Sessions and API keys

Browser sessions expire after 12 hours of inactivity. API keys do not expire, but admins
can rotate or revoke them at any time from **Settings → API keys**. A revoked key stops
working within one minute.
