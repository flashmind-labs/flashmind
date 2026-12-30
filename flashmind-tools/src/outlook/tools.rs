//! The full set of Outlook tools.

use std::sync::Arc;

use anyhow::Result;
use flashmind_types::Tool;

use super::calendar::tools::*;
use super::contacts::tools::*;
use super::mail::tools::*;
use super::{OutlookClient, OutlookConfig, scopes};

/// The Outlook tools: the read tools, plus the write tools unless `readonly`.
pub(crate) fn service_tools(config: OutlookConfig, readonly: bool) -> Result<Vec<Arc<dyn Tool>>> {
    let c = Arc::new(OutlookClient::new(config, scopes(readonly))?);
    let mut tools: Vec<Arc<dyn Tool>> = vec![
        Arc::new(OutlookListMessagesTool { client: c.clone() }),
        Arc::new(OutlookGetMessageTool { client: c.clone() }),
        Arc::new(OutlookListFoldersTool { client: c.clone() }),
        Arc::new(OutlookListEventsTool { client: c.clone() }),
        Arc::new(OutlookGetEventTool { client: c.clone() }),
        Arc::new(OutlookListContactsTool { client: c.clone() }),
        Arc::new(OutlookGetContactTool { client: c.clone() }),
    ];
    if !readonly {
        let write_tools: [Arc<dyn Tool>; 9] = [
            Arc::new(OutlookSendMailTool { client: c.clone() }),
            Arc::new(OutlookCreateDraftTool { client: c.clone() }),
            Arc::new(OutlookBatchUpdateTool { client: c.clone() }),
            Arc::new(OutlookBatchMoveTool { client: c.clone() }),
            Arc::new(OutlookBatchDeleteTool { client: c.clone() }),
            Arc::new(OutlookCreateEventTool { client: c.clone() }),
            Arc::new(OutlookUpdateEventTool { client: c.clone() }),
            Arc::new(OutlookDeleteEventTool { client: c.clone() }),
            Arc::new(OutlookCreateContactTool { client: c.clone() }),
        ];
        tools.extend(write_tools);
    }
    Ok(tools)
}
