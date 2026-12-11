---
id: sql-connection-timeout-app-service
title: App Service cannot connect to Azure SQL Database (timeouts or login errors)
tags: [azure-sql, app-service, networking]
---
## Symptoms
The app logs `A network-related or instance-specific error occurred`, `Connection Timeout Expired`, or `Cannot open server ... requested by the login. Client with IP address ... is not allowed to access the server`.

## Cause
- The SQL server firewall does not allow the App Service outbound IPs.
- The database uses a private endpoint, but the app is not VNet-integrated or cannot resolve `privatelink.database.windows.net`.
- Connection pool exhaustion under load (connections not disposed), which shows as timeouts only at peak.

## Fix
1. Public access: add the App Service outbound IP addresses to the SQL server firewall, or enable "Allow Azure services and resources to access this server" (this allows all of Azure, so prefer private networking for production).
2. Private endpoint: enable VNet integration on the app, link the private DNS zone `privatelink.database.windows.net` to the VNet, and check `nslookup <server>.database.windows.net` from the Kudu console returns a private IP.
3. Pooling: make sure connections are disposed (`using` blocks), and add retry logic for transient errors (for example `EnableRetryOnFailure` in Entity Framework Core).

## Verify
`tcpping <server>.database.windows.net:1433` from the Kudu console succeeds and the app's health check passes.
