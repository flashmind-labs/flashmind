//! The unit tests install a TLS provider at startup. Hosts of the library do not.

#[tokio::test]
async fn a_public_lookup_needs_no_installed_tls_provider() {
    let error = flashmind_llm::openrouter::fetch_model_endpoints("not-a-model-id")
        .await
        .unwrap_err();
    assert!(error.to_string().contains("not-a-model-id"), "{error}");
}
