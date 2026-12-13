# AWS monthly cost and credit runway

Measured 2026-12-11 for AWS account `656853518106`, with nothing changed on the account.

**Hands-off answer:** the AWS credits pay every AWS charge until **2028-07-31**, the expiry date of the
AWS Activate credit, about 19.6 months after 2026-12-11. From 2028-08-01 AWS bills the card on file
about **$45 a month** for the same resources. About **$289** of the AWS Activate credit expires unused.

## Sources

- **Credits:** `billing:GetCredits` (`accountId` 656853518106, `startDate` 2026-01-01).
- **Resources:** `ec2:DescribeInstances`, `DescribeVolumes`, `DescribeAddresses`, `DescribeSnapshots`
  and `DescribeNatGateways` in all 17 enabled regions. Only `us-east-1` holds resources.
- **Rates:** Cost Explorer `GetCostAndUsage` by usage type, 2026-12-08 to 2026-12-10, which matches the
  us-east-1 on-demand list prices used below.
- **Spend so far:** Cost Explorer by record type, 2026-07 to 2026-12, and the November 2026 invoice
  (`invoicing:ListInvoiceSummaries`: $4.81 usage, $4.81 credits, $0.00 due, $0.00 tax).

`freetier:GetAccountPlanState` reports only $182.58 of remaining credits, because the free-tier plan
state omits the AWS Activate credit. `billing:GetCredits` is the complete source.

## Credits

| Credit | Credit id | Granted | Remaining | Estimated after December accruals | Starts | Expires |
|---|---|---|---|---|---|---|
| AWS Activate – Founders | 10065136122 | $1,000.00 | $1,000.00 | $1,000.00 | 2026-07-01 | 2028-07-31 |
| AWS Free Tier | 10064162793 | $100.00 | $84.87 | $82.58 | 2026-07-13 | 2027-07-13 |
| Explore AWS: Launch an instance using EC2 | 10065138503 | $20.00 | $20.00 | $20.00 | 2026-07-30 | 2027-07-13 |
| Explore AWS: Create an Aurora or RDS database | 10065206543 | $20.00 | $20.00 | $20.00 | 2026-08-01 | 2027-07-13 |
| Explore AWS: Create a web app using AWS Lambda | 10065206733 | $20.00 | $20.00 | $20.00 | 2026-08-01 | 2027-07-13 |
| Explore AWS: Set up a cost budget using AWS Budgets | 10065206892 | $20.00 | $20.00 | $20.00 | 2026-08-01 | 2027-07-13 |
| Explore AWS: Use a foundation model in the Amazon Bedrock playground | 10065207020 | $20.00 | $20.00 | $20.00 | 2026-08-01 | 2027-07-13 |
| **Total** | | **$1,200.00** | **$1,184.87** | **$1,182.58** | | |

Every credit is `ENABLED`, applies after discounts, and covers Amazon Elastic Compute Cloud, Amazon
Virtual Private Cloud (the public IPv4 address), AWS Data Transfer and Amazon CloudWatch. AWS applies the
credit that expires soonest first, so the free-tier and Explore AWS credits ($182.58, expiring
2027-07-13) are spent before the AWS Activate credit.

## Monthly cost of the current resources

Every billed resource on the account, at us-east-1 on-demand prices and 730 hours a month:

| Resource | State | Rate | Per month |
|---|---|---|---|
| `anubis-prod` (`i-0dfbca92cc6d714e8`), t3.medium | running | $0.0416 an hour | $30.37 |
| `vol-014af69aadc41dd84`, 80 GiB gp3, attached to `anubis-prod` | in use | $0.08 a GiB-month | $6.40 |
| Public IPv4 address 52.44.2.239 (`eipalloc-0879a131e149529ed`) | in use | $0.005 an hour | $3.65 |
| `WINDOWS_TEST` (`i-0e76bf387777d5f31`), t3.micro: `vol-0d5f0feda8016241c`, 30 GiB gp3 | instance stopped, volume billed | $0.08 a GiB-month | $2.40 |
| `windows_test_large` (`i-0a284c682335dbb9f`), t3.large: `vol-085ffbe01a8a09ed6`, 30 GiB gp3 | instance stopped, volume billed | $0.08 a GiB-month | $2.40 |
| Regional data transfer and tenant count | | measured | about $0.15 |
| **Total** | | | **about $45.37** |

A stopped instance bills no compute hours, but the volume of a stopped instance is still billed.
Deleting the two stopped Windows test instances and both 30 GiB volumes lowers the total to about
$40.57 a month; the lower total does not move the 2028-07-31 date and only adds to the unused credit.

## Month-by-month schedule

December 2026 counts the 21 days from 2026-12-11; the charges accrued before 2026-12-11 are already in the
$1,182.58 estimate. Compute and the public address are billed by the hour, so a 31-day month costs more
than a 30-day month; volumes are billed by the GiB-month.

| Month | Days | Cost | Paid by free-tier and Explore AWS credits | Paid by AWS Activate credit | Paid by card | Free-tier and Explore AWS left | AWS Activate left |
|---|---|---|---|---|---|---|---|
| 2026-12 | 21 | $31.18 | $31.18 | $0.00 | $0.00 | $151.40 | $1,000.00 |
| 2027-01 | 31 | $46.02 | $46.02 | $0.00 | $0.00 | $105.38 | $1,000.00 |
| 2027-02 | 28 | $42.67 | $42.67 | $0.00 | $0.00 | $62.71 | $1,000.00 |
| 2027-03 | 31 | $46.02 | $46.02 | $0.00 | $0.00 | $16.69 | $1,000.00 |
| 2027-04 | 30 | $44.90 | $16.69 | $28.21 | $0.00 | $0.00 | $971.79 |
| 2027-05 | 31 | $46.02 | $0.00 | $46.02 | $0.00 | $0.00 | $925.77 |
| 2027-06 | 30 | $44.90 | $0.00 | $44.90 | $0.00 | $0.00 | $880.87 |
| 2027-07 | 31 | $46.02 | $0.00 | $46.02 | $0.00 | $0.00 | $834.85 |
| 2027-08 | 31 | $46.02 | $0.00 | $46.02 | $0.00 | $0.00 | $788.83 |
| 2027-09 | 30 | $44.90 | $0.00 | $44.90 | $0.00 | $0.00 | $743.93 |
| 2027-10 | 31 | $46.02 | $0.00 | $46.02 | $0.00 | $0.00 | $697.91 |
| 2027-11 | 30 | $44.90 | $0.00 | $44.90 | $0.00 | $0.00 | $653.00 |
| 2027-12 | 31 | $46.02 | $0.00 | $46.02 | $0.00 | $0.00 | $606.98 |
| 2028-01 | 31 | $46.02 | $0.00 | $46.02 | $0.00 | $0.00 | $560.96 |
| 2028-02 | 29 | $43.78 | $0.00 | $43.78 | $0.00 | $0.00 | $517.18 |
| 2028-03 | 31 | $46.02 | $0.00 | $46.02 | $0.00 | $0.00 | $471.16 |
| 2028-04 | 30 | $44.90 | $0.00 | $44.90 | $0.00 | $0.00 | $426.26 |
| 2028-05 | 31 | $46.02 | $0.00 | $46.02 | $0.00 | $0.00 | $380.24 |
| 2028-06 | 30 | $44.90 | $0.00 | $44.90 | $0.00 | $0.00 | $335.34 |
| 2028-07 | 31 | $46.02 | $0.00 | $46.02 | $0.00 | $0.00 | $289.32 (expires 2028-07-31) |
| 2028-08 | 31 | $46.02 | $0.00 | $0.00 | $46.02 | $0.00 | $0.00 |
| 2028-09 | 30 | $44.90 | $0.00 | $0.00 | $44.90 | $0.00 | $0.00 |

## Milestones

- **About 2027-04-12:** the free-tier and Explore AWS credits run out, before the 2027-07-13 expiry,
  so none of the $182.58 is wasted.
- **2028-07-31:** the AWS Activate credit expires with about $289.32 unused.
- **2028-08-01 onward:** the card on file pays about $45 a month.

## Headroom

- **Spending all $1,182.58 by 2028-07-31** allows about $60 a month on average, about $15 a month above
  the current burn.
- **Resizing `anubis-prod` to t3.large** ($0.0832 an hour) raises the burn to about $75.70 a month and
  uses up the credits around 2028-03, before the AWS Activate expiry.

## Assumptions

- On-demand list prices and a steady workload. Outbound traffic through the Cloudflare tunnel is
  billed as data transfer and grows with traffic.
- Tax: the November 2026 invoice charged $0.00 tax. Whether the credits cover tax, if tax is ever
  charged, is not verified.
- No new AWS resources. Anything added (snapshots, a second instance, RDS) draws on the same credits.
