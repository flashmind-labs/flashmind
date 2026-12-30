//! Messaging tools (Twilio SMS/WhatsApp, SMTP email).
//!
//! Gated behind the `messaging` feature flag. Twilio tools use the REST API
//! via `reqwest`; SMTP tools use the `lettre` crate for email delivery.

pub mod smtp;
pub mod twilio;
pub mod types;

// ---------------------------------------------------------------------------
// Twilio config
// ---------------------------------------------------------------------------

/// Configuration for the Twilio REST API.
pub struct TwilioConfig {
    /// Twilio Account SID.
    pub account_sid: String,
    /// Twilio Auth Token.
    pub auth_token: String,
    /// Default sender phone number in E.164 format (e.g. `+15551234567`).
    pub from_number: String,
}

// ---------------------------------------------------------------------------
// SMTP config
// ---------------------------------------------------------------------------

/// Configuration for SMTP email delivery.
#[derive(Clone)]
pub struct SmtpConfig {
    /// SMTP server hostname (e.g. `smtp.gmail.com`).
    pub host: String,
    /// SMTP server port (typically 587 for STARTTLS, 465 for implicit TLS).
    pub port: u16,
    /// SMTP username.
    pub username: String,
    /// SMTP password or app password.
    pub password: String,
    /// Default sender email address (e.g. `user@example.com`).
    pub from_address: String,
}

// ---------------------------------------------------------------------------
// Combined config
// ---------------------------------------------------------------------------

/// Combined messaging configuration.
///
/// Either or both of `twilio` and `smtp` may be provided depending on which
/// channels the agent should have access to.
pub struct MessagingConfig {
    /// Twilio configuration for SMS and WhatsApp.
    pub twilio: Option<TwilioConfig>,
    /// SMTP configuration for email.
    pub smtp: Option<SmtpConfig>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use flashmind_types::ToolCall;
    use tokio_util::sync::CancellationToken;

    #[tokio::test]
    async fn a_cancelled_call_does_not_send() {
        let config = MessagingConfig {
            twilio: Some(TwilioConfig {
                account_sid: "AC_test".into(),
                auth_token: "tok".into(),
                from_number: "+15550001111".into(),
            }),
            smtp: Some(SmtpConfig {
                host: "smtp.example.com".into(),
                port: 587,
                username: "user@example.com".into(),
                password: "password".into(),
                from_address: "user@example.com".into(),
            }),
        };
        let tools = crate::ToolBuilder::new().messaging(config).build();
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert_eq!(tools.list().len(), 5);
        for name in tools.list() {
            let call = ToolCall {
                id: "call".into(),
                name: name.to_string(),
                arguments: serde_json::json!({}),
            };
            // A call that starts fails on its missing arguments instead.
            let result = tools.execute(&call, None, &cancelled).await;
            assert_eq!(result.output(), format!("Tool '{name}' cancelled"));
        }
    }
}
