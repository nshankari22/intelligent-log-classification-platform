"""Original log templates for the synthetic dataset.

Structure
---------
Each label has several **template families**. A family is one kind of event
(e.g. "a deployment was rolled back") written in 2-3 different phrasings
(*variants*). The train/test split happens at the family level, so the test set
contains event types and wordings the model has never seen: it measures
generalisation instead of memorisation.

Variants use ``{slot}`` placeholders filled by the generators in ``slots.py``.
The same slot name used twice in one template gets the same value.

Some overlap between labels is intentional, because real logs are ambiguous
(e.g. a single failed login is an Authentication Event, a burst of them is a
Security Incident). That ambiguity is what the confidence check and the LLM
fallback exist for.
"""

from __future__ import annotations

from dataclasses import dataclass

from logclf.core.labels import Label


@dataclass(frozen=True)
class TemplateFamily:
    label: Label
    key: str
    variants: tuple[str, ...]

    @property
    def family_id(self) -> str:
        return f"{_slug(self.label)}.{self.key}"

    def template_id(self, index: int) -> str:
        return f"{self.family_id}#{index}"


def _slug(label: Label) -> str:
    return label.value.lower().replace(" ", "_")


def _families(label: Label, spec: dict[str, tuple[str, ...]]) -> list[TemplateFamily]:
    return [TemplateFamily(label, key, variants) for key, variants in spec.items()]


# =============================================================================
# Sources typically emitting each label (unknown sources are mixed in separately)
# =============================================================================
LABEL_SOURCES: dict[Label, tuple[str, ...]] = {
    Label.AUTHENTICATION_EVENT: ("auth-service", "api-gateway", "user-db"),
    Label.SECURITY_INCIDENT: ("edge-firewall", "auth-service", "api-gateway"),
    Label.SYSTEM_NOTIFICATION: ("notification-worker", "k8s-controller", "monitoring-agent"),
    Label.CRITICAL_ERROR: ("payment-service", "order-service", "k8s-controller", "inventory-db"),
    Label.WARNING: ("api-gateway", "order-service", "payment-service", "monitoring-agent"),
    Label.RESOURCE_USAGE: ("monitoring-agent", "k8s-controller"),
    Label.API_ACTIVITY: ("api-gateway", "order-service", "payment-service"),
    Label.DATABASE_EVENT: ("inventory-db", "user-db", "order-service"),
    Label.DEPLOYMENT_EVENT: ("ci-runner", "k8s-controller"),
    Label.CONFIGURATION_CHANGE: ("config-service", "k8s-controller", "edge-firewall"),
    Label.OTHER: (
        "notification-worker",
        "order-service",
        "api-gateway",
        "payment-service",
        "monitoring-agent",
    ),
}

#: Sources deliberately absent from configs/sources.yaml.
UNKNOWN_SOURCES: tuple[str, ...] = (
    "legacy-batch-07",
    "vendor-sync",
    "partner-edi-bridge",
    "ops-laptop-12",
    "unregistered-host",
    "mainframe-gateway",
)


# =============================================================================
# Families
# =============================================================================
AUTHENTICATION = _families(
    Label.AUTHENTICATION_EVENT,
    {
        "login_success": (
            "User {user} logged in successfully from {ip}",
            "Login succeeded for {user} (ip={ip}, method={auth_method})",
            "{user} authenticated via {auth_method} from {ip}",
        ),
        "logout": (
            "User {user} logged out after {minutes} minutes",
            "Session closed by {user} on explicit logout",
            "{user} signed out from {small} devices",
        ),
        "login_failed_once": (
            "Failed login for {user}: invalid password",
            "Authentication failed for {user} from {ip} (bad credentials)",
            "Login rejected for {user}: incorrect username or password",
        ),
        "token_issued": (
            "Access token issued for client {client} (expires in {seconds}s)",
            "OAuth2 token refreshed for user {user}",
            "New JWT generated for {user} with scope {scope}",
        ),
        "mfa": (
            "MFA challenge sent to {user} via {mfa}",
            "{user} completed {mfa} verification",
            "Two-factor code accepted for {user} on device {device}",
        ),
        "session_expired": (
            "Session {hex} for {user} expired due to inactivity",
            "Idle session timeout for {user} after {minutes} minutes",
            "Session token for {user} is no longer valid; re-authentication required",
        ),
        "password_reset": (
            "Password reset requested for {user}",
            "{user} changed their password successfully",
            "Password reset link sent to {user}@{domain}",
        ),
        "account_lockout": (
            "Account {user} locked after {small} failed login attempts",
            "User {user} temporarily locked out for {minutes} minutes",
            "Login disabled for {user} pending identity verification",
        ),
        "sso": (
            "SAML assertion validated for {user} from identity provider {idp}",
            "SSO login via {idp} completed for {user}",
            "OIDC callback processed for {user} (provider {idp})",
        ),
        "service_credentials": (
            "API key {key_prefix}**** authenticated for service {service}",
            "Service account {service} authenticated with client credentials",
            "Machine-to-machine token granted to {service}",
        ),
        "role_at_login": (
            "Role {role} assigned to {user} at login",
            "{user} switched active role to {role}",
            "Permissions refreshed for {user} after directory group sync",
        ),
        "registration": (
            "New account registered for {user}@{domain}",
            "Account {user} created and pending email verification",
            "Email address verified for {user}",
        ),
    },
)

SECURITY = _families(
    Label.SECURITY_INCIDENT,
    {
        "brute_force": (
            "Brute-force attack detected against {user} from {ip}",
            "Possible password spraying: {count} accounts targeted from {ip}",
            "{count} failed logins in {seconds}s from {ip} - attack suspected",
        ),
        "ip_blocked": (
            "IP {ip} blocked after {count} failed attempts",
            "Firewall banned {ip} for {minutes} minutes due to suspicious traffic",
            "Added {ip} to deny list (threat score {score})",
        ),
        "sql_injection": (
            "SQL injection attempt blocked on {path} from {ip}",
            "WAF rule {waf_rule} triggered: SQL injection payload in parameter '{param}'",
            "Malicious query string detected in request to {path}",
        ),
        "xss": (
            "Cross-site scripting payload rejected in field '{param}'",
            "WAF blocked script injection attempt targeting {path}",
            "Reflected XSS pattern detected in request from {ip}",
        ),
        "privilege_escalation": (
            "Unauthorized privilege escalation attempt by {user}",
            "{user} attempted to access admin endpoint {path} without permission",
            "Suspicious sudo usage by {user} on {host}",
        ),
        "malware": (
            "Malware signature {malware} found in uploaded file {filename}",
            "Antivirus quarantined {filename} on {host}",
            "Infected attachment detected and isolated: {filename}",
        ),
        "port_scan": (
            "Port scan detected from {ip} ({count} ports in {seconds}s)",
            "Network reconnaissance activity from {ip} flagged by IDS",
            "IDS alert: SYN sweep against subnet {subnet}",
        ),
        "exfiltration": (
            "Unusual outbound transfer of {size_mb} MB to {ip} flagged as possible exfiltration",
            "Large data export by {user} outside business hours",
            "DLP policy violation: sensitive data sent to external domain {domain}",
        ),
        "tampering": (
            "TLS certificate mismatch for {domain} - possible man-in-the-middle",
            "Invalid signature on webhook from {ip}; request rejected as forged",
            "Tampered JWT detected: signature verification failed for {user}",
        ),
        "anomalous_login": (
            "Impossible travel: {user} logged in from {country} and {country2} "
            "within {minutes} minutes",
            "Login for {user} from unrecognized device in {country} flagged as risky",
            "Anomalous login location for {user} ({country})",
        ),
        "ddos": (
            "Volumetric DDoS detected: {count} requests/s from {small} sources",
            "Traffic spike matches DDoS pattern; edge mitigation enabled",
            "SYN flood mitigation activated on {host}",
        ),
        "secret_leak": (
            "Hardcoded credential detected in commit {hex} of repository {repo}",
            "Exposed API key for {service} found in public log output",
            "Secret scanning alert: cloud access key committed to {repo}",
        ),
    },
)

SYSTEM_NOTIFICATION = _families(
    Label.SYSTEM_NOTIFICATION,
    {
        "backup": (
            "Scheduled backup {job} completed in {seconds}s",
            "Nightly backup of {db} finished successfully ({size_mb} MB)",
            "Backup snapshot {hex} stored in {region}",
        ),
        "service_started": (
            "Service {service} started on port {port}",
            "{service} is up and listening on port {port}",
            "Worker {service} initialized with {small} threads",
        ),
        "job_finished": (
            "Cron job {job} finished with exit code 0",
            "Scheduled task {job} ran successfully in {seconds}s",
            "Job {job} completed; next run at {clock}",
        ),
        "graceful_shutdown": (
            "Service {service} shutting down gracefully",
            "Received SIGTERM, draining connections for {service}",
            "{service} stopped cleanly after {seconds}s",
        ),
        "health_ok": (
            "Health check passed for {service}",
            "All dependencies of {service} report healthy",
            "Readiness probe succeeded for pod {pod}",
        ),
        "cache_maintenance": (
            "Cache warmed with {count} entries for {service}",
            "Cache for {service} cleared by scheduled maintenance",
            "Search index for {service} rebuilt in {seconds}s",
        ),
        "notifications_sent": (
            "Daily summary email sent to {count} subscribers",
            "Notification batch {hex} delivered to {count} recipients",
            "Push notifications dispatched for campaign {campaign}",
        ),
        "maintenance_window": (
            "Maintenance window started for {service}",
            "Scheduled maintenance on {host} completed",
            "System entering maintenance mode for {minutes} minutes",
        ),
        "housekeeping": (
            "Log files rotated for {service}",
            "Archived {count} log files older than {small} days",
            "Temporary files cleaned up on {host}: {size_mb} MB freed",
        ),
        "data_sync": (
            "Catalog sync completed: {count} items updated",
            "Data sync with partner {partner} finished successfully",
            "Inventory feed imported ({count} records)",
        ),
        "time_sync": (
            "Clock synchronized with NTP server {host}",
            "Time drift on {host} corrected by {ms} ms",
            "System time on {host} updated from upstream time source",
        ),
        "report_generated": (
            "Monthly report {report} generated and stored",
            "Report {report} exported to {filename}",
            "Analytics digest for {date} prepared and published",
        ),
    },
)

CRITICAL_ERROR = _families(
    Label.CRITICAL_ERROR,
    {
        "process_crash": (
            "Service {service} crashed with signal SIGSEGV",
            "Fatal: {service} terminated unexpectedly (exit code {exit_code})",
            "Process {pid} of {service} aborted with core dump",
        ),
        "out_of_memory": (
            "OOMKilled: container {pod} exceeded memory limit and was terminated",
            "Out of memory: kernel killed process {pid} ({service})",
            "{service} failed with java.lang.OutOfMemoryError: Java heap space",
        ),
        "database_down": (
            "Database {db} is unreachable; all connection attempts failed",
            "Primary database {db} went down - writes unavailable",
            "Lost connection to {db} cluster and failover did not complete",
        ),
        "data_corruption": (
            "Data corruption detected in table {table}: checksum mismatch",
            "Index on {table} corrupted; queries returning inconsistent results",
            "Unrecoverable read error on volume {volume}",
        ),
        "business_flow_halted": (
            "Payment processing halted: provider {partner} rejecting all transactions",
            "All checkout attempts failing with error {err_code}",
            "Order pipeline stopped: {count} orders stuck in processing",
        ),
        "disk_full_failure": (
            "Disk full on {host}: writes failing for {service}",
            "No space left on device while writing to {volume}",
            "Write failed: filesystem {volume} remounted read-only after errors",
        ),
        "unhandled_exception": (
            "Unhandled exception in {service}: {exception}",
            "Fatal error in request handler: {exception} - service restarting",
            "Critical: {exception} in main loop of {service}",
        ),
        "outage": (
            "Outage: {service} unavailable in {region}",
            "All replicas of {service} are failing health checks",
            "Node {host} is NotReady; {count} pods evicted",
        ),
        "tls_failure": (
            "TLS certificate for {domain} expired; HTTPS requests failing",
            "Service mesh mTLS handshake failing across cluster",
            "All requests to {domain} rejected: certificate validation error",
        ),
        "broker_down": (
            "Message broker {broker} unreachable; events are being dropped",
            "Kafka cluster lost quorum; producers blocked",
            "Queue {queue} rejected all writes: broker storage exhausted",
        ),
        "data_loss": (
            "Data loss: {count} records failed to persist and were discarded",
            "Transaction log truncated unexpectedly; recent writes lost",
            "Replication broken: replica {host} diverged from primary",
        ),
        "hardware_failure": (
            "Kernel panic - not syncing on host {host}",
            "Hardware failure: RAID array degraded beyond recovery on {host}",
            "Host {host} rebooted after fatal machine check exception",
        ),
    },
)

WARNING = _families(
    Label.WARNING,
    {
        "retrying": (
            "Request to {service} failed, retrying ({small}/{max_retry})",
            "Transient error contacting {partner}; will retry in {seconds}s",
            "Retry attempt {small} scheduled for job {job}",
        ),
        "deprecation": (
            "Endpoint {path} is deprecated and will be removed in {version}",
            "Parameter '{param}' is deprecated; use '{param2}' instead",
            "Client library {version} is outdated and no longer recommended",
        ),
        "slow_response": (
            "Response time for {path} above target: {ms} ms",
            "Slow upstream: {service} took {ms} ms to respond",
            "Latency SLO at risk for {service} (p95 {ms} ms)",
        ),
        "expiry_ahead": (
            "TLS certificate for {domain} expires in {small} days",
            "Signing key rotation due in {small} days",
            "License for {product} will expire in {small} days",
        ),
        "fallback_used": (
            "Cache unavailable, falling back to database for {service}",
            "Recommendation service timed out; serving default results",
            "Using stale configuration because config-service did not respond",
        ),
        "pressure_building": (
            "Queue {queue} backlog growing: {count} messages pending",
            "Connection pool for {db} nearly exhausted ({small} free)",
            "Thread pool saturation approaching for {service}",
        ),
        "bad_input_tolerated": (
            "Invalid value '{value}' for field '{param}', using default",
            "Skipped {small} malformed records during import",
            "Unknown header '{param}' ignored",
        ),
        "quota_approaching": (
            "Client {client} is approaching its rate limit ({pct}% used)",
            "API quota for {partner} at {pct}%; throttling may occur",
            "Burst limit nearly reached for tenant {tenant}",
        ),
        "config_drift": (
            "Configuration drift detected between {host} and {host2}",
            "Feature flag {flag} missing for environment {env}; assuming disabled",
            "Environment variable {envvar} not set, using fallback value",
        ),
        "degraded_mode": (
            "{service} running in degraded mode: {small} of {max_retry} replicas available",
            "Read replica {host} lagging; reads may be stale",
            "Partial results returned: {small} shards did not respond",
        ),
        "non_fatal_error": (
            "Non-critical error while sending analytics event, ignored",
            "Failed to update thumbnail for {filename}; will be regenerated later",
            "Email to {user}@{domain} soft-bounced, will retry delivery",
        ),
        "timing_skew": (
            "Clock skew of {ms} ms detected on {host}",
            "Heartbeat from {host} delayed by {seconds}s",
            "Scheduler missed run of {job} by {seconds}s",
        ),
    },
)

RESOURCE_USAGE = _families(
    Label.RESOURCE_USAGE,
    {
        "cpu": (
            "CPU usage at {pct}% on {host}",
            "Average CPU load {load} over last 5 minutes on {host}",
            "{service} consuming {pct}% CPU",
        ),
        "memory": (
            "Memory usage at {pct}% on node {host}",
            "{service} heap usage {size_mb} MB of {size_mb2} MB",
            "Resident memory for pid {pid}: {size_mb} MB",
        ),
        "disk_space": (
            "Disk usage reached {pct}% on volume {volume}",
            "{volume} has {gb} GB free of {gb2} GB",
            "Inode usage at {pct}% on {host}",
        ),
        "network": (
            "Network throughput {mbps} Mbps inbound on {host}",
            "Egress bandwidth for {service} at {mbps} Mbps",
            "Packets per second on interface {iface}: {count}",
        ),
        "gpu": (
            "GPU {small} utilization {pct}% (memory {gb} GB)",
            "GPU memory usage at {pct}% on {host}",
            "Inference node {host} GPU temperature {temp}C at {pct}% load",
        ),
        "quota_usage": (
            "Storage quota for tenant {tenant} at {pct}%",
            "Project {project} has used {gb} GB of its {gb2} GB quota",
            "API call volume this month: {count} of {count2}",
        ),
        "connection_counts": (
            "Active connections on {host}: {count}",
            "Open file descriptors for {service}: {count}",
            "{service} has {count} concurrent sessions",
        ),
        "container_metrics": (
            "Pod {pod} using {millicores}m CPU and {size_mb}Mi memory",
            "Container {pod} resource snapshot: cpu={millicores}m mem={size_mb}Mi",
            "Namespace {namespace} requests {millicores}m CPU in total",
        ),
        "disk_io": (
            "Disk IOPS on {volume}: {count} read / {count2} write",
            "I/O wait at {pct}% on {host}",
            "Average disk latency {ms} ms on {volume}",
        ),
        "swap_paging": (
            "Swap usage is {pct}% on {host}",
            "{host} swapped {size_mb} MB in the last minute",
            "Page faults per second on {host}: {count}",
        ),
        "capacity": (
            "Autoscaler observed average utilization {pct}% for {service}",
            "HPA metrics for {service}: cpu {pct}% against target {target_pct}%",
            "Capacity report: {service} at {pct}% of provisioned throughput",
        ),
        "storage_growth": (
            "Database {db} size grew to {gb} GB",
            "Table {table} occupies {gb} GB on disk",
            "Object storage bucket {bucket} holds {gb} GB across {count} objects",
        ),
    },
)

API_ACTIVITY = _families(
    Label.API_ACTIVITY,
    {
        "access_line": (
            "{method} {path} status={status} duration={ms}ms client={ip}",
            '{ip} - "{method} {path} HTTP/1.1" {status} {bytes}',
            "request method={method} path={path} status={status} latency={ms}ms",
        ),
        "rate_limited": (
            "Rate limit exceeded for client {client} on {path} (HTTP 429)",
            "Throttled {count} requests from API key {key_prefix}****",
            "429 Too Many Requests returned to {client}",
        ),
        "webhooks": (
            "Webhook delivered to {url} (status {status})",
            "Outgoing webhook {event} sent to partner {partner}",
            "Received webhook {event} from {partner}",
        ),
        "outbound_calls": (
            "Called {partner} API {path} in {ms} ms",
            "Upstream request to {service}{path} returned {status}",
            "External API {partner} responded {status} after {ms} ms",
        ),
        "route_not_found": (
            "Route not found: {method} {path}",
            "404 returned for unknown endpoint {path}",
            "No handler registered for {method} {path}",
        ),
        "graphql": (
            "GraphQL query {operation} executed in {ms} ms",
            "GraphQL mutation {operation} by client {client} succeeded",
            "Persisted query {hex} served from cache",
        ),
        "routing": (
            "Client {client} called API version {api_version} endpoint {path}",
            "Request routed to {service} {api_version} for {path}",
            "API gateway matched route {path} -> {service}",
        ),
        "bad_request": (
            "400 Bad Request: missing parameter '{param}' on {path}",
            "Request validation failed for {path}: field '{param}' required",
            "Rejected malformed JSON body on {method} {path}",
        ),
        "grpc": (
            "gRPC call {grpc_method} completed with status OK in {ms} ms",
            "gRPC {grpc_method} returned UNAVAILABLE from {service}",
            "Streaming RPC {grpc_method} opened by {client}",
        ),
        "data_retrieval": (
            "Returned page {small} of {path} ({count} items)",
            "Client {client} fetched {count} records from {path}",
            "Search API returned {count} results in {ms} ms",
        ),
        "edge_handling": (
            "CORS preflight for {path} from origin {domain}",
            "Request to {path} missing Authorization header, responded 401",
            "API key accepted for {client} on {path}",
        ),
        "traffic_summary": (
            "{count} API requests served in the last minute",
            "Endpoint {path} handled {count} calls today",
            "Top endpoint by traffic: {path} ({count} requests)",
        ),
    },
)

DATABASE = _families(
    Label.DATABASE_EVENT,
    {
        "migration": (
            "Migration {migration} applied to database {db}",
            "Schema migration {migration} rolled back on {db}",
            "Database {db} upgraded to schema version {small}",
        ),
        "slow_query": (
            "Slow query on {db}.{table} took {ms} ms",
            "Query plan for {table} uses a sequential scan ({ms} ms)",
            "Long-running query detected on {db} (pid {pid}, {seconds}s)",
        ),
        "locking": (
            "Deadlock detected on table {table}; transaction {hex} rolled back",
            "Lock wait timeout exceeded on {db}.{table}",
            "Row lock contention on {table}: {small} waiting transactions",
        ),
        "replication": (
            "Replica {host} replication lag {seconds}s behind primary",
            "Replication from {db} primary resumed",
            "New read replica {host} attached to {db}",
        ),
        "connections": (
            "Connection pool for database {db} resized to {count} connections",
            "Opened new connection to {db} ({small} active)",
            "Database connection to {db} recycled after {minutes} minutes",
        ),
        "index_maintenance": (
            "Index {table}_idx created on {db}",
            "Rebuilt index on {table} in {seconds}s",
            "Vacuum completed on {db}.{table}, {count} dead tuples removed",
        ),
        "transactions": (
            "Transaction {hex} committed on {db} ({count} rows)",
            "Transaction rolled back on {db}: constraint violation on {table}",
            "Bulk insert of {count} rows into {table} completed",
        ),
        "failover": (
            "Database failover: {host} promoted to primary for {db}",
            "Primary switchover for {db} completed in {seconds}s",
            "Cluster {db} elected new leader {host}",
        ),
        "archiving": (
            "Point-in-time recovery enabled for {db}",
            "WAL archive segment {hex} shipped for {db}",
            "Logical dump of {db}.{table} exported",
        ),
        "sql_errors": (
            "Syntax error in SQL statement near '{param}'",
            "Unique constraint violated on {table}.{param}",
            "Foreign key check failed inserting into {table}",
        ),
        "statistics": (
            "Table statistics refreshed for {db}",
            "Analyze completed for {table} ({count} rows sampled)",
            "Query cache hit rate for {db} is {pct}%",
        ),
        "nosql": (
            "MongoDB collection {table} sharded on key '{param}'",
            "Redis keyspace {small} expired {count} keys",
            "Elasticsearch index {table}-{date} rolled over",
        ),
    },
)

DEPLOYMENT = _families(
    Label.DEPLOYMENT_EVENT,
    {
        "rollout": (
            "Deployment {pod_base} rolled out to {env} ({small}/{small} replicas ready)",
            "Rolling update of {service} to {version} completed in {env}",
            "{service} {version} is now live in {env}",
        ),
        "release": (
            "Release {version} deployed by {deployer}",
            "Tagged release {version} for {service}",
            "Release notes published for {service} {version}",
        ),
        "rollback": (
            "Rolled back {service} from {version} to {version2}",
            "Automatic rollback triggered for {service} after failed health checks",
            "Deployment of {service} {version} reverted in {env}",
        ),
        "build_success": (
            "Build #{build} for {service} succeeded in {seconds}s",
            "CI pipeline {build} passed all {count} tests",
            "Docker image {image}:{version} built and pushed",
        ),
        "build_failure": (
            "Build #{build} failed at stage {stage}",
            "Pipeline for {service} failed: {small} tests failing",
            "Image push for {image} rejected by registry",
        ),
        "progressive_delivery": (
            "Canary for {service} {version} receiving {pct}% of traffic",
            "Canary analysis passed for {service}; promoting to stable",
            "Blue/green switch completed: {service} now serving from green",
        ),
        "scheduling": (
            "Scaled deployment {service} from {small} to {small2} replicas",
            "Pod {pod} scheduled on node {host}",
            "New ReplicaSet {pod_base}-{hex5} created",
        ),
        "infrastructure_as_code": (
            "Helm release {service} upgraded to chart {version}",
            "Terraform apply completed: {small} added, {small2} changed",
            "Infrastructure plan for {env} applied by {deployer}",
        ),
        "approvals": (
            "Deployment to {env} approved by {user}",
            "Change request CR-{num} approved for {service} release",
            "Production deploy of {service} waiting for manual approval",
        ),
        "artifacts": (
            "Artifact {service}-{version}.tar.gz uploaded to repository",
            "Container image {image}@sha256:{hex} promoted to {env}",
            "Serverless function {service} updated to version {small}",
        ),
        "release_process": (
            "Deploy freeze lifted for {env}",
            "Deployment window opened for {service}",
            "Release train {version} cut from main branch",
        ),
        "restarts_for_rollout": (
            "Restarted all pods of {service} to pick up new image",
            "Recreated statefulset {service} with updated spec",
            "Rollout status: {service} {small}/{small2} pods updated",
        ),
    },
)

CONFIGURATION = _families(
    Label.CONFIGURATION_CHANGE,
    {
        "feature_flags": (
            "Feature flag {flag} enabled for {pct}% of users",
            "Feature flag {flag} disabled in {env}",
            "Toggled {flag} to {boolean} for tenant {tenant}",
        ),
        "key_changed": (
            "Config key {cfg_key} changed from {old} to {new} by {user}",
            "Setting {cfg_key} updated: {old} -> {new}",
            "{user} set {cfg_key}={new} in {env}",
        ),
        "secret_rotation": (
            "Secret {secret} rotated for {service}",
            "Database password for {db} updated in vault",
            "API credentials for {partner} replaced; old key revoked",
        ),
        "environment_variables": (
            "Environment variable {envvar} added to {service}",
            "Removed environment variable {envvar} from {service} deployment",
            "{envvar} changed for {service} in {env}",
        ),
        "reload": (
            "Configuration reloaded for {service} (revision {small})",
            "{service} picked up new config version {hex}",
            "Hot reload of settings applied to {service} without restart",
        ),
        "log_level": (
            "Log level for {service} changed from {level} to {level2}",
            "Debug logging enabled for {service} for {minutes} minutes",
            "Verbosity of {service} logger set to {level2}",
        ),
        "network_rules": (
            "Firewall rule {waf_rule} added allowing port {port} from {subnet}",
            "Security group {sg} updated: ingress on port {port} removed",
            "Allow-list for {service} updated with {small} new entries",
        ),
        "dns": (
            "DNS record {domain} updated to point to {ip}",
            "TTL for {domain} lowered to {seconds}s",
            "CNAME for {domain} switched to {domain2}",
        ),
        "limits": (
            "Rate limit for {path} changed to {count} requests per minute",
            "Max connections for {db} raised to {count}",
            "Timeout for {service} set to {ms} ms",
        ),
        "policies": (
            "IAM policy {policy} attached to role {role}",
            "Retention policy for {table} changed to {small} days",
            "Backup schedule changed to every {small} hours",
        ),
        "config_files": (
            "Updated {config_file} on {host} (checksum {hex})",
            "Configuration file {config_file} modified by {user}",
            "New version of {config_file} pushed to {count} hosts",
        ),
        "scaling_policy": (
            "Autoscaling policy for {service} changed: min={small} max={small2}",
            "Replica target for {service} set to {small}",
            "Scaling threshold for {service} updated to {pct}% CPU",
        ),
    },
)

OTHER = _families(
    Label.OTHER,
    {
        "debug_trace": (
            "DEBUG entering {func}() with {small} args",
            "trace span={hex} parent={hex2} op={func}",
            "Variable dump: x={small}, y={small2}, flag={boolean}",
        ),
        "ui_telemetry": (
            "User clicked button '{ui_button}' on page {page}",
            "Page view {page} by visitor {visitor}",
            "Scroll depth {pct}% on {page}",
        ),
        "business_events": (
            "Cart abandoned with {small} items worth {money}",
            "Newsletter opened by subscriber {visitor}",
            "Coupon {coupon} applied to order {num}",
        ),
        "placeholder_text": (
            "hello world {small}",
            "test test {num}",
            "lorem ipsum dolor sit amet {small}",
        ),
        "developer_prints": (
            "got here {small}",
            "value is {small2}",
            "=== start {func} ===",
        ),
        "rendering": (
            "Rendering template {page} with {small} widgets",
            "Thumbnail {filename} resized to {small}x{small2}",
            "Translation key '{param}' resolved for locale {locale}",
        ),
        "encoded_blobs": (
            "{b64}",
            "0x{hex} 0x{hex2} 0x{hex3}",
            "payload={b64}",
        ),
        "experiments": (
            "A/B experiment {experiment} assigned variant {variant} to {visitor}",
            "Recommendation shown: product {num}",
            "Survey response recorded ({rating}/5)",
        ),
        "off_topic": (
            "Weather widget reports {temp} degrees in {city}",
            "Lunch order placed for team {team}",
            "Meeting notes saved for sprint {small}",
        ),
        "stack_fragments": (
            "  at {func} ({filename}:{small})",
            'File "{pyfile}", line {small}, in {func}',
            "... {small} more frames",
        ),
    },
)

ALL_FAMILIES: tuple[TemplateFamily, ...] = tuple(
    AUTHENTICATION
    + SECURITY
    + SYSTEM_NOTIFICATION
    + CRITICAL_ERROR
    + WARNING
    + RESOURCE_USAGE
    + API_ACTIVITY
    + DATABASE
    + DEPLOYMENT
    + CONFIGURATION
    + OTHER
)


def families_by_label() -> dict[Label, list[TemplateFamily]]:
    grouped: dict[Label, list[TemplateFamily]] = {}
    for family in ALL_FAMILIES:
        grouped.setdefault(family.label, []).append(family)
    return grouped
