-- Example SQL queries (CRM/SAP-style account data)
-- These are illustrative and map to common operational reporting requests.

-- 1) Duplicate emails (potential duplicate accounts)
SELECT email, COUNT(*) AS cnt
FROM customer_accounts
GROUP BY email
HAVING COUNT(*) > 1
ORDER BY cnt DESC;

-- 2) Expired / expiring credentials in next 60 days
SELECT account_id, first_name, last_name, npi, state, credentialing_license_expiry
FROM customer_accounts
WHERE credentialing_license_expiry <= CURRENT_DATE + INTERVAL '60 days'
ORDER BY credentialing_license_expiry;

-- 3) Accounts missing critical fields (completeness)
SELECT
  SUM(CASE WHEN email IS NULL OR email = '' THEN 1 ELSE 0 END) AS missing_email,
  SUM(CASE WHEN npi IS NULL OR npi = '' THEN 1 ELSE 0 END) AS missing_npi,
  SUM(CASE WHEN address_line1 IS NULL OR address_line1 = '' THEN 1 ELSE 0 END) AS missing_address
FROM customer_accounts;

-- 4) New accounts created by month (trend)
SELECT DATE_TRUNC('month', created_date) AS created_month, COUNT(*) AS new_accounts
FROM customer_accounts
GROUP BY 1
ORDER BY 1;

-- 5) Account volume by source system (vendor / CRM feed health)
SELECT source_system, COUNT(*) AS accounts
FROM customer_accounts
GROUP BY source_system
ORDER BY accounts DESC;
