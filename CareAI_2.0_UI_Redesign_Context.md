# CareAI 2.0 – Complete UI/UX Redesign Context (Phase 8A)

- **Branch:** `careai-v2-phase-8` (branched from verified `careai-v2-p7` @ `c8dd064168b8764d5ebb3950c27dc91701dc2a3f`)
- **Framework:** Flask 3 + Jinja2 + Bootstrap 5.3.3 (CDN) + Bootstrap Icons 1.11.3 (CDN) + Chart.js (CDN) + Vanilla JS
- **Important Constraint:** Preserve all Jinja template inheritance, element IDs/JS fetch contracts, CSRF headers (`X-CSRFToken`), role guards, safety overrides, and privacy disclosures. Keep CareAI strictly non-diagnostic.

## 1. Verified Architecture Counts
- **Blueprints (10):** auth, chat, checkin, counselor, dashboard, eval_centre, intelligence, journal, planning, privacy
- **Routes & APIs:** 54
- **Database Tables:** 25 (activity_feedback, agent_traces, alerts, audit_logs, case_summaries, chat_messages, checkins, confirmed_themes, consent_history, counselor_access_scopes, counselor_notifications, counselor_reviews, eval_runs, journals, llm_metrics, plan_activities, plan_revisions, retention_policies, retrieval_metrics, user_consents, user_memories, users, voice_preferences, wellbeing_insights, wellbeing_plans)
- **HTML Templates:** 15
- **Static Assets:** 16 (1 global stylesheet: `static/css/style.css`)

## 2. Existing Design Tokens (`static/css/style.css`)
- **Palette:** `--bg-deep: #0a0b0e`, `--bg-canvas: #0e0f14`, `--card-surface: #15161c`, `--card-surface-hover: #1b1c24`, `--card-border: rgba(255,255,255,0.07)`, `--accent-warm: #ffbc7d`, `--accent-blue: #0b84fe`, `--accent-emerald: #10b981`, `--accent-rose: #f43f5e`, `--accent-purple: #a855f7`, `--accent-cyan: #06b6d4`
- **Typography:** Body `'Inter'`, Headings `'Plus Jakarta Sans'` (`font-weight: 700`, `letter-spacing: -0.03em`)
- **Radii & Elevation:** `--radius-sm: 10px`, `--radius-md: 16px`, `--radius-lg: 22px`, `--radius-xl: 28px`, `backdrop-filter: blur(20px)`

## 3. Complete Template Inventory & Frontend-Backend Contracts
### `templates/base.html` (155 lines)
- **Extends:** None (base template)
- **Inline Styles:** 5 | **Script Blocks:** 3 | **ARIA Attributes:** 4
- **Critical Element IDs:** navbarNav
- **Fetch / API Endpoints:** Form/GET only

### `templates/dashboard.html` (1 lines)
- **Extends:** dashboard/dashboard.html
- **Inline Styles:** 0 | **Script Blocks:** 0 | **ARIA Attributes:** 0
- **Critical Element IDs:** None
- **Fetch / API Endpoints:** Form/GET only

### `templates/admin/eval_centre.html` (205 lines)
- **Extends:** base.html
- **Inline Styles:** 7 | **Script Blocks:** 1 | **ARIA Attributes:** 0
- **Critical Element IDs:** agentLatencyChart, evalAlertBox, evalAlertInner, latestEvalBox, runEvalBtn, windowSelect
- **Fetch / API Endpoints:** {{ url_for(

### `templates/auth/base_auth.html` (23 lines)
- **Extends:** base.html
- **Inline Styles:** 0 | **Script Blocks:** 0 | **ARIA Attributes:** 0
- **Critical Element IDs:** None
- **Fetch / API Endpoints:** Form/GET only

### `templates/auth/login.html` (119 lines)
- **Extends:** base.html
- **Inline Styles:** 16 | **Script Blocks:** 1 | **ARIA Attributes:** 0
- **Critical Element IDs:** fillDemoBtn
- **Fetch / API Endpoints:** Form/GET only

### `templates/auth/register.html` (110 lines)
- **Extends:** base.html
- **Inline Styles:** 13 | **Script Blocks:** 0 | **ARIA Attributes:** 0
- **Critical Element IDs:** None
- **Fetch / API Endpoints:** Form/GET only

### `templates/chat/chat.html` (531 lines)
- **Extends:** base.html
- **Inline Styles:** 41 | **Script Blocks:** 1 | **ARIA Attributes:** 12
- **Critical Element IDs:** ${uid}, agentActivityBody, agentActivityCollapse, agentActivityCount, chatForm, chatInput, chatMessages, clearChatBtn, micBtn, micCancelBtn, micLabel, micStopBtn, sendBtn, ttsSpeakBtn, ttsSpeedSelect, ttsStopBtn, typingIndicator, voiceLangSelect, voiceStatusBadge
- **Fetch / API Endpoints:** /api/chat/history, /api/voice/capabilities, /api/voice/tts, {{ url_for(

### `templates/checkin/checkin.html` (471 lines)
- **Extends:** base.html
- **Inline Styles:** 26 | **Script Blocks:** 1 | **ARIA Attributes:** 0
- **Critical Element IDs:** agentPipelineContainer, agentResponse, anxiety, anxietyVal, checkinForm, evalStatusBadge, isolationVal, isolation_score, mood, moodVal, previewBadge, previewScore, recommendationsList, resultCard, safetyBanner, safetyText, sleepVal, sleep_quality, stress, stressVal, submitCheckinBtn
- **Fetch / API Endpoints:** {{ url_for(

### `templates/counselor/dashboard.html` (460 lines)
- **Extends:** base.html
- **Inline Styles:** 23 | **Script Blocks:** 2 | **ARIA Attributes:** 3
- **Critical Element IDs:** alertFilterSelect, alertModal, alertModalLabel, alertsTable, modalAlertId, modalAlertNotes, modalAlertStatus, patientCaseloadTable, patientSearchInput, saveAlertStatusBtn, {{ a.id }}, {{ ap.user_id }}, {{ ps.patient.id }}, {{ rev.id }}
- **Fetch / API Endpoints:** /api/counselor/alert/${alertId}/status, /api/counselor/intelligence/case-summary/${btn.dataset.uid}, /api/counselor/review/${btn.dataset.sid}

### `templates/counselor/patient_detail.html` (463 lines)
- **Extends:** base.html
- **Inline Styles:** 17 | **Script Blocks:** 1 | **ARIA Attributes:** 0
- **Critical Element IDs:** btnGenCaseSummary, btnGenNarrative, btnSaveSummary, caseSummaryCard, content-alerts, content-chat, content-checkins, content-journal, content-saved-summaries, narrativeContent, narrativeLoading, narrativeSummaryText, narrativeThemesContainer, narrativeTrajectoryBadge, patientTabs, patientTabsContent, sumChanges, sumConcerns, sumCounselorEdits, sumHistory, sumOverview, sumPatterns, sumRecs, sumRisks, summaryStatusBadge, summaryViewTitle, tab-alerts, tab-chat, tab-checkins, tab-journal, tab-saved-summaries
- **Fetch / API Endpoints:** /api/counselor/case-summary/generate/${PATIENT_ID}, /api/counselor/case-summary/save, /api/counselor/narrative/${PATIENT_ID}

### `templates/dashboard/dashboard.html` (418 lines)
- **Extends:** base.html
- **Inline Styles:** 29 | **Script Blocks:** 1 | **ARIA Attributes:** 1
- **Critical Element IDs:** distressChart, metricsChart
- **Fetch / API Endpoints:** {{ url_for(

### `templates/intelligence/intelligence.html` (263 lines)
- **Extends:** base.html
- **Inline Styles:** 19 | **Script Blocks:** 1 | **ARIA Attributes:** 0
- **Critical Element IDs:** intelDaysSelect, intelTrendChart, timelineContainer, timelineSourceFilter, why_{{ loop.index }}, {{ ins.id }}, {{ t.id }}
- **Fetch / API Endpoints:** /api/intelligence/insights/${btn.dataset.id}/feedback, /api/intelligence/themes/${btn.dataset.id}, /api/intelligence/timeline?days={{ days }}&source=${encodeURIComponent(this.value)}

### `templates/journal/journal.html` (375 lines)
- **Extends:** base.html
- **Inline Styles:** 30 | **Script Blocks:** 1 | **ARIA Attributes:** 1
- **Critical Element IDs:** emotionsContainer, emotionsWrapper, emptyReflectionsMsg, journalAgentResponse, journalContent, journalForm, journalKeyObservation, journalResultCard, journalSafetyBanner, journalSafetyText, journalSaveToast, journalSuggestionsList, journalSuggestionsWrapper, observationWrapper, previousReflectionsContainer, previousReflectionsList, saveJournalBtn, sentimentBadge, sentimentBadgeContainer
- **Fetch / API Endpoints:** {{ url_for(

### `templates/planning/plan.html` (192 lines)
- **Extends:** base.html
- **Inline Styles:** 6 | **Script Blocks:** 1 | **ARIA Attributes:** 0
- **Critical Element IDs:** planFormMsg, planGenForm, planGoal, planMaxMin, planPeriod, whyPlanCollapse, {{ plan.id }}
- **Fetch / API Endpoints:** /api/plan/activity/${btn.dataset.act}/feedback, /api/plan/generate, /api/plan/status

### `templates/privacy/privacy.html` (528 lines)
- **Extends:** base.html
- **Inline Styles:** 24 | **Script Blocks:** 1 | **ARIA Attributes:** 2
- **Critical Element IDs:** ${id}, ${m.id}, addMemoryForm, auditLogsBody, autoExpireEnabled, chatRetentionDays, clearAllChatsBtn, clearMemoriesBtn, consent-{{ c.scope }}, deleteSelectedChatsBtn, exportBtn, exportForm, exportPassword, journalRetentionDays, memCategory, memContent, memoryListContainer, meta-{{ c.scope }}, overviewChatCount, overviewCounselorState, overviewJournalCount, privacyAlertBox, privacyAlertInner, privacyChatList, privacyJournalList, retentionForm, {{ j.id }}, {{ m.id }}
- **Fetch / API Endpoints:** /api/privacy/journals/${id}, /api/privacy/memories/${b.dataset.id}, {{ url_for(

## 4. Complete Route & API Map (54 Endpoints)
- `GET` `/` -> `index`
- `GET` `/admin/eval-centre` -> `eval_centre.eval_dashboard`
- `GET` `/api/admin/eval/metrics` -> `eval_centre.api_eval_metrics`
- `POST` `/api/admin/eval/run` -> `eval_centre.api_eval_run`
- `POST` `/api/chat` -> `chat.chat`
- `GET` `/api/chat/history` -> `chat.get_history`
- `DELETE` `/api/chat/history` -> `chat.clear_history`
- `POST` `/api/checkin` -> `checkin.create_checkin`
- `GET` `/api/checkins` -> `checkin.list_checkins`
- `POST` `/api/counselor/alert/<int:alert_id>/status` -> `counselor.update_alert_status`
- `GET` `/api/counselor/case-summary/<int:summary_id>` -> `counselor.api_get_case_summary`
- `POST` `/api/counselor/case-summary/generate/<int:user_id>` -> `counselor.api_generate_case_summary`
- `POST` `/api/counselor/case-summary/save` -> `counselor.api_save_case_summary`
- `POST` `/api/counselor/intelligence/case-summary/<int:user_id>` -> `counselor.api_counselor_explainable_summary`
- `GET` `/api/counselor/intelligence/overview` -> `counselor.api_counselor_intel_overview`
- `POST` `/api/counselor/narrative/<int:user_id>` -> `counselor.api_get_narrative_synthesis`
- `POST` `/api/counselor/review/<int:summary_id>` -> `counselor.api_counselor_hitl_review`
- `GET` `/api/dashboard` -> `dashboard.dashboard_data`
- `POST` `/api/intelligence/insights/<int:insight_id>/feedback` -> `intelligence.api_insight_feedback`
- `GET` `/api/intelligence/summary` -> `intelligence.api_intelligence_summary`
- `POST` `/api/intelligence/themes/<int:theme_id>` -> `intelligence.api_update_theme`
- `GET` `/api/intelligence/timeline` -> `intelligence.api_intelligence_timeline`
- `POST` `/api/journal` -> `journal.create_journal`
- `GET` `/api/journals` -> `journal.list_journals`
- `POST` `/api/plan/activity/<int:activity_id>/feedback` -> `planning.api_activity_feedback`
- `GET` `/api/plan/current` -> `planning.api_plan_current`
- `POST` `/api/plan/generate` -> `planning.api_plan_generate`
- `POST` `/api/plan/status` -> `planning.api_plan_status`
- `GET` `/api/privacy/audit-logs` -> `privacy.api_audit_logs`
- `DELETE,POST` `/api/privacy/chat/messages` -> `privacy.api_delete_chat_messages`
- `GET,POST` `/api/privacy/consents` -> `privacy.api_consents`
- `POST` `/api/privacy/export` -> `privacy.api_export_data`
- `DELETE` `/api/privacy/journals/<int:journal_id>` -> `privacy.api_delete_journal`
- `GET,POST` `/api/privacy/memories` -> `privacy.api_memories`
- `DELETE,PATCH` `/api/privacy/memories/<int:memory_id>` -> `privacy.api_memory_item`
- `DELETE` `/api/privacy/memories/clear` -> `privacy.api_clear_memories`
- `POST` `/api/privacy/retention` -> `privacy.api_retention`
- `GET` `/api/voice/capabilities` -> `chat.voice_capabilities`
- `GET,POST` `/api/voice/preferences` -> `chat.voice_preferences`
- `POST` `/api/voice/transcribe` -> `chat.voice_transcribe`
- `POST` `/api/voice/tts` -> `chat.voice_tts`
- `GET` `/chat` -> `chat.chat_page`
- `GET` `/checkin` -> `checkin.checkin_page`
- `GET` `/counselor/dashboard` -> `counselor.counselor_dashboard`
- `GET` `/counselor/patient/<int:user_id>` -> `counselor.patient_detail`
- `GET` `/dashboard` -> `dashboard.dashboard`
- `GET` `/health` -> `health`
- `GET` `/intelligence` -> `intelligence.intelligence_page`
- `GET` `/journal` -> `journal.journal_page`
- `GET,POST` `/login` -> `auth.login`
- `GET` `/logout` -> `auth.logout`
- `GET` `/plan` -> `planning.plan_page`
- `GET` `/privacy` -> `privacy.privacy_centre`
- `GET,POST` `/register` -> `auth.register`

## 5. Mandatory Preservation & Mobbin Reference Categories
- **Safety & Privacy Must-Haves:** Crisis override banner (`988` / `14416`), non-diagnostic disclaimers, Agent Activity collapsible trace, Sources & Evidence panel, Voice privacy disclosure & editable transcript before sending, Consent toggles (opt-in default False), Re-auth before JSON export, Counselor HITL `awaiting_review` badges.
- **Suggested Mobbin Search Categories:** Mental wellbeing & mood tracking apps, AI chat & voice companion interfaces, Personal health analytics dashboards, Habit/activity planners, Clinical/counselor review portals, Privacy & consent control centers, AI observability dashboards.
