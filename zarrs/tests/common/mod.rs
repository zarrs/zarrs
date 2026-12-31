//! Items shared by the integration tests.
#![allow(dead_code)]

#[cfg(feature = "async")]
use zarrs::storage::storage_adapter::sync_to_async::SyncToAsyncSpawnBlocking;

/// Spawns blocking tasks with [`tokio`].
#[cfg(feature = "async")]
pub(crate) struct TokioSpawnBlocking;

#[cfg(feature = "async")]
impl SyncToAsyncSpawnBlocking for TokioSpawnBlocking {
    async fn spawn_blocking<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        tokio::task::spawn_blocking(f).await.unwrap()
    }
}
