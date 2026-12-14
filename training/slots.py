"""Random value generators for template placeholders.

Every generator takes the shared ``random.Random`` instance, so a dataset is fully
reproducible from its seed. Vocabularies are small and invented for this project.
"""

from __future__ import annotations

import base64
import random
import string
from collections.abc import Callable

SlotGenerator = Callable[[random.Random], str]

_FIRST = (
    "alice",
    "bob",
    "carol",
    "dmitri",
    "elena",
    "farah",
    "gustavo",
    "hana",
    "ivan",
    "jun",
    "kemal",
    "lucia",
    "mateo",
    "nadia",
    "oskar",
    "priya",
    "quinn",
    "rafael",
    "sofia",
    "tariq",
)
_SERVICES = (
    "auth-service",
    "api-gateway",
    "payment-service",
    "order-service",
    "search-api",
    "cart-service",
    "notification-worker",
    "billing-engine",
    "catalog-service",
    "pricing-service",
    "shipping-service",
    "recommendation-api",
    "report-builder",
)
_DBS = ("billing", "orders", "users", "inventory", "analytics", "sessions", "catalog", "ledger")
_TABLES = (
    "invoices",
    "orders",
    "users",
    "payments",
    "audit_log",
    "carts",
    "shipments",
    "products",
    "refunds",
    "subscriptions",
)
_HOST_PREFIXES = ("web", "db-node", "worker", "cache", "edge", "batch", "gpu-node", "ingest")
_REGIONS = ("us-east-1", "us-west-2", "eu-west-1", "eu-central-1", "ap-south-1", "sa-east-1")
_ENVS = ("production", "staging", "development", "canary", "qa")
_JOBS = (
    "nightly-report",
    "cleanup-temp",
    "sync-catalog",
    "rebuild-search",
    "expire-sessions",
    "export-ledger",
    "refresh-rates",
    "purge-cache",
)
_FLAGS = (
    "new-checkout-flow",
    "dark-mode",
    "beta-search",
    "fast-refunds",
    "smart-routing",
    "one-click-pay",
    "v2-dashboard",
    "async-invoicing",
)
_CFG_KEYS = (
    "http.timeout_ms",
    "db.pool.max",
    "cache.ttl_seconds",
    "log.retention_days",
    "queue.batch_size",
    "retry.max_attempts",
    "upload.max_mb",
    "session.idle_minutes",
)
_PATH_ROOTS = (
    "/api/v1/orders",
    "/api/v2/users",
    "/api/v2/payments",
    "/checkout",
    "/login",
    "/api/v1/search",
    "/api/v2/invoices",
    "/admin/settings",
    "/api/v1/carts",
    "/health",
)
_PARTNERS = (
    "stripe-like-pay",
    "acme-logistics",
    "globex-tax",
    "initech-crm",
    "umbrella-sms",
    "contoso-mail",
    "northwind-erp",
)
_EXCEPTIONS = (
    "NullPointerException",
    "KeyError: 'customer_id'",
    "ConnectionResetError",
    "IndexOutOfBoundsException",
    "segmentation fault",
    "TypeError: undefined is not a function",
    "StackOverflowError",
    "AssertionError: invariant violated",
)
_COUNTRIES = (
    "Brazil",
    "Germany",
    "India",
    "Japan",
    "Kenya",
    "Canada",
    "Poland",
    "Vietnam",
    "Mexico",
    "Norway",
)
_FUNCS = (
    "process_batch",
    "render_page",
    "compute_totals",
    "handle_event",
    "parse_row",
    "load_profile",
    "build_index",
    "merge_results",
)
_PAGES = ("/home", "/pricing", "/product/123", "/blog/launch", "/cart", "/account", "/faq")


def _pick(options: tuple[str, ...]) -> SlotGenerator:
    return lambda rng: rng.choice(options)


def _int(low: int, high: int) -> SlotGenerator:
    return lambda rng: str(rng.randint(low, high))


def _hex(length: int) -> SlotGenerator:
    return lambda rng: "".join(rng.choice("0123456789abcdef") for _ in range(length))


def _user(rng: random.Random) -> str:
    style = rng.random()
    if style < 0.45:
        return f"{rng.choice(_FIRST)}.{rng.choice(string.ascii_lowercase)}"
    if style < 0.75:
        return f"u{rng.randint(10000, 99999)}"
    if style < 0.9:
        return f"{rng.choice(_FIRST)}{rng.randint(1, 99)}"
    return f"svc-{rng.choice(_JOBS)}"


def _ip(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    first = rng.choice((23, 45, 81, 103, 141, 176, 185, 198, 203))
    return f"{first}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def _host(rng: random.Random) -> str:
    return f"{rng.choice(_HOST_PREFIXES)}-{rng.randint(1, 40)}"


def _pod(rng: random.Random) -> str:
    return f"{rng.choice(_SERVICES)}-{_hex(5)(rng)}-{_hex(5)(rng)}"


def _path(rng: random.Random) -> str:
    root = rng.choice(_PATH_ROOTS)
    return f"{root}/{rng.randint(1, 99999)}" if rng.random() < 0.5 else root


def _version(rng: random.Random) -> str:
    return f"v{rng.randint(1, 9)}.{rng.randint(0, 30)}.{rng.randint(0, 20)}"


def _pct(rng: random.Random) -> str:
    return f"{rng.uniform(40, 99.9):.1f}" if rng.random() < 0.5 else str(rng.randint(40, 99))


def _date(rng: random.Random) -> str:
    return f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def _clock(rng: random.Random) -> str:
    return f"{rng.randint(0, 23):02d}:{rng.choice(('00', '15', '30', '45'))} UTC"


def _domain(rng: random.Random) -> str:
    return f"{rng.choice(('shop', 'api', 'mail', 'id', 'cdn', 'portal'))}." + rng.choice(
        ("example.com", "example.org", "corp.example", "example.net")
    )


def _filename(rng: random.Random) -> str:
    stem = rng.choice(("invoice", "report", "upload", "avatar", "export", "statement", "backup"))
    ext = rng.choice(("pdf", "csv", "zip", "png", "docx", "tar.gz"))
    return f"{stem}_{rng.randint(100, 9999)}.{ext}"


def _b64(rng: random.Random) -> str:
    raw = bytes(rng.getrandbits(8) for _ in range(rng.randint(12, 30)))
    return base64.b64encode(raw).decode("ascii")


def _money(rng: random.Random) -> str:
    return f"${rng.randint(5, 900)}.{rng.randint(0, 99):02d}"


SLOTS: dict[str, SlotGenerator] = {
    # people & identity
    "user": _user,
    "client": _pick(("mobile-app", "web-spa", "partner-portal", "cli-tool", "ios-app", "pos-07")),
    "auth_method": _pick(("password", "SSO", "OAuth2", "API key", "passkey", "magic link")),
    "mfa": _pick(("TOTP", "SMS", "WebAuthn", "push approval", "email code")),
    "device": _pick(("iPhone-14", "Pixel-8", "MacBook-Pro", "ThinkPad-X1", "Galaxy-S23")),
    "idp": _pick(("okta-like-idp", "azure-ad", "google-workspace", "keycloak", "onelogin")),
    "scope": _pick(("read:orders", "write:payments", "admin:all", "read:profile", "openid")),
    "key_prefix": _hex(6),
    "role": _pick(("admin", "billing-viewer", "support-agent", "auditor", "developer", "owner")),
    "visitor": lambda rng: f"v-{rng.randint(100000, 999999)}",
    "deployer": _pick(("ci-runner", "release-bot", "ops-admin", "argo-sync", "jenkins")),
    "team": _pick(("payments", "platform", "growth", "search", "mobile")),
    # network
    "ip": _ip,
    "subnet": lambda rng: f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.0/24",
    "domain": _domain,
    "domain2": _domain,
    "url": lambda rng: f"https://{_domain(rng)}/hooks/{rng.randint(1, 999)}",
    "port": lambda rng: str(rng.choice((80, 443, 5432, 6379, 8080, 8443, 9090, 3000, 22))),
    "iface": _pick(("eth0", "eth1", "ens5", "bond0")),
    "country": _pick(_COUNTRIES),
    "country2": _pick(_COUNTRIES),
    "city": _pick(("Lisbon", "Nairobi", "Osaka", "Toronto", "Krakow", "Lima")),
    # infrastructure
    "host": _host,
    "host2": _host,
    "service": _pick(_SERVICES),
    "pod": _pod,
    "pod_base": lambda rng: f"{rng.choice(_SERVICES)}-{_hex(4)(rng)}",
    "namespace": _pick(("payments", "default", "platform", "data", "edge")),
    "region": _pick(_REGIONS),
    "env": _pick(_ENVS),
    "volume": _pick(("/var/lib/data", "/mnt/logs", "/srv/uploads", "/dev/nvme1n1", "/data")),
    "bucket": _pick(("media-assets", "raw-events", "invoice-archive", "ml-datasets")),
    "broker": _pick(("kafka-1", "rabbitmq-main", "nats-cluster", "pulsar-a")),
    "queue": _pick(("orders-queue", "email-queue", "refunds-queue", "events-stream")),
    "image": lambda rng: f"registry.example.com/{rng.choice(_SERVICES)}",
    "stage": _pick(("unit-tests", "lint", "integration-tests", "docker-build", "security-scan")),
    "sg": lambda rng: f"sg-{_hex(8)(rng)}",
    "repo": _pick(("payments-core", "web-frontend", "infra-live", "data-pipelines")),
    # data
    "db": _pick(_DBS),
    "table": _pick(_TABLES),
    "migration": lambda rng: f"{rng.randint(1, 250):04d}_{rng.choice(_TABLES)}_changes",
    "param": _pick(("customer_id", "amount", "currency", "page_size", "email", "sort", "q")),
    "param2": _pick(("customerId", "total", "currency_code", "limit", "contact_email")),
    "value": _pick(("-1", "abc", "9999999", "null", "''", "NaN")),
    "operation": _pick(("GetOrders", "UpdateProfile", "ListInvoices", "CreateRefund")),
    "grpc_method": _pick(("payments.v1.Charge", "orders.v2.Get", "users.v1.Lookup")),
    "event": _pick(("order.created", "payment.succeeded", "invoice.paid", "user.deleted")),
    "api_version": _pick(("v1", "v2", "v3", "2026-01-15")),
    "method": _pick(("GET", "POST", "PUT", "DELETE", "PATCH")),
    "status": lambda rng: str(rng.choice((200, 200, 201, 204, 301, 400, 401, 403, 404, 500, 502))),
    "path": _path,
    "func": _pick(_FUNCS),
    "page": _pick(_PAGES),
    "ui_button": _pick(("Buy now", "Add to cart", "Sign up", "Learn more", "Download")),
    "locale": _pick(("fr-CA", "de-DE", "pt-BR", "ja-JP", "es-MX")),
    "pyfile": _pick(("/app/handlers.py", "/srv/worker/tasks.py", "/opt/app/utils.py")),
    "experiment": _pick(("exp-pricing-07", "exp-onboarding-2", "exp-search-rank")),
    "variant": _pick(("A", "B", "control", "treatment")),
    "coupon": lambda rng: f"SAVE{rng.randint(5, 50)}",
    "campaign": _pick(("spring-sale", "welcome-series", "winback-q3", "product-launch")),
    "report": _pick(("revenue-summary", "churn-analysis", "sla-compliance", "usage-by-tenant")),
    "product": _pick(("geo-db", "pdf-renderer", "search-engine", "mapping-sdk")),
    "policy": _pick(("read-only-s3", "billing-admin", "deploy-pipeline", "audit-reader")),
    "secret": _pick(("stripe-webhook-secret", "jwt-signing-key", "smtp-password", "db-root")),
    "config_file": _pick(("nginx.conf", "app.yaml", "haproxy.cfg", "settings.toml")),
    "envvar": _pick(("FEATURE_FLAGS_URL", "MAX_WORKERS", "REDIS_URL", "PAYMENT_TIMEOUT")),
    "cfg_key": _pick(_CFG_KEYS),
    "flag": _pick(_FLAGS),
    "job": _pick(_JOBS),
    "partner": _pick(_PARTNERS),
    "exception": _pick(_EXCEPTIONS),
    "malware": _pick(("Trojan.GenericKD", "Ransom.Locker", "Backdoor.Agent", "Worm.Autorun")),
    "waf_rule": lambda rng: f"WAF-{rng.randint(900, 990)}",
    "err_code": lambda rng: f"E{rng.randint(1000, 9999)}",
    "level": _pick(("INFO", "WARN", "ERROR")),
    "level2": _pick(("DEBUG", "TRACE", "INFO")),
    "boolean": _pick(("true", "false")),
    "old": _int(1, 5000),
    "new": _int(1, 5000),
    "filename": _filename,
    "b64": _b64,
    "money": _money,
    "date": _date,
    "clock": _clock,
    "tenant": lambda rng: f"tenant-{rng.randint(100, 999)}",
    "project": lambda rng: f"proj-{rng.randint(10, 99)}",
    "build": _int(1000, 9999),
    "num": _int(1000, 99999),
    # ids & numbers
    "hex": _hex(12),
    "hex2": _hex(12),
    "hex3": _hex(8),
    "hex5": _hex(5),
    "pid": _int(300, 65000),
    "exit_code": lambda rng: str(rng.choice((1, 2, 134, 137, 139, 255))),
    "small": _int(2, 12),
    "small2": _int(2, 30),
    "rating": _int(1, 5),
    "max_retry": _int(3, 10),
    "count": _int(15, 9000),
    "count2": _int(15, 9000),
    "score": _int(60, 100),
    "minutes": _int(1, 180),
    "seconds": _int(1, 900),
    "ms": _int(40, 9500),
    "bytes": _int(120, 90000),
    "size_mb": _int(16, 8192),
    "size_mb2": _int(8192, 16384),
    "gb": _int(1, 900),
    "gb2": _int(1000, 4000),
    "mbps": _int(10, 9500),
    "millicores": _int(50, 4000),
    "load": lambda rng: f"{rng.uniform(0.2, 16):.2f}",
    "temp": _int(35, 92),
    "pct": _pct,
    "target_pct": lambda rng: str(rng.choice((50, 60, 70, 80))),
    "version": _version,
    "version2": _version,
}
