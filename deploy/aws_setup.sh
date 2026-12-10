#!/usr/bin/env bash
# One-time AWS setup for the production EC2 instance. Run aws_setup.sh in AWS
# CloudShell (region us-east-1) signed in as an administrator:
#
#   curl -fsSLO https://raw.githubusercontent.com/efwoods/anubis/main/deploy/aws_setup.sh
#   ADMINISTRATOR_ADDRESS=<public IPv4 address of the machine that will scp> bash aws_setup.sh
#
# Find the address on the machine that will scp with:
#   curl -s https://checkip.amazonaws.com
#
# aws_setup.sh creates, and skips whatever already exists:
#   1. an instance role and instance profile (Systems Manager only)
#   2. a security group with ONE inbound rule: SSH from ADMINISTRATOR_ADDRESS
#   3. one t3.medium instance, Ubuntu 24.04, 80 GiB encrypted gp3
#   4. the GitHub OpenID Connect provider and a deploy role that only the main
#      branch of efwoods/anubis and efwoods/anubis-customer-portal can assume
#
# The only resources that cost money are the instance, the 80 GiB volume and
# the public IPv4 address (about $40 a month in total).
set -euo pipefail

: "${ADMINISTRATOR_ADDRESS:?Set ADMINISTRATOR_ADDRESS to the public IPv4 address that will scp to the instance}"

region=us-east-1
# INSTANCE_NAME names an existing EC2 instance to adopt when the Name tag of
# the existing EC2 instance is not "anubis" (an EC2 instance made by hand).
instance_name=${INSTANCE_NAME:-anubis}
instance_type=t3.medium
volume_size_gibibytes=80
key_pair_name=aws-key-anubis
instance_role_name=anubis-ec2-instance
security_group_name=anubis-production
deploy_role_name=anubis-github-deploy
github_provider_host=token.actions.githubusercontent.com
ubuntu_image_parameter=/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id

export AWS_DEFAULT_REGION="$region"
account_identifier=$(aws sts get-caller-identity --query Account --output text)

# --- 1. Instance role and instance profile -----------------------------------
if ! aws iam get-role --role-name "$instance_role_name" >/dev/null 2>&1; then
    aws iam create-role --role-name "$instance_role_name" \
        --assume-role-policy-document '{
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Principal": {"Service": "ec2.amazonaws.com"},
                "Action": "sts:AssumeRole"
            }]
        }' >/dev/null
    echo "Created role $instance_role_name"
fi
aws iam attach-role-policy --role-name "$instance_role_name" \
    --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
if ! aws iam get-instance-profile --instance-profile-name "$instance_role_name" >/dev/null 2>&1; then
    aws iam create-instance-profile --instance-profile-name "$instance_role_name" >/dev/null
    aws iam add-role-to-instance-profile --instance-profile-name "$instance_role_name" \
        --role-name "$instance_role_name"
    echo "Created instance profile $instance_role_name"
    # A new instance profile takes a few seconds to become usable by EC2.
    sleep 20
fi

# --- 2. Security group -------------------------------------------------------
if ! aws ec2 describe-key-pairs --key-names "$key_pair_name" >/dev/null 2>&1; then
    echo "Key pair $key_pair_name does not exist in $region." >&2
    exit 1
fi
vpc_identifier=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true \
    --query 'Vpcs[0].VpcId' --output text)
if [ "$vpc_identifier" = "None" ]; then
    echo "No default VPC in $region." >&2
    exit 1
fi
security_group_identifier=$(aws ec2 describe-security-groups \
    --filters "Name=group-name,Values=$security_group_name" "Name=vpc-id,Values=$vpc_identifier" \
    --query 'SecurityGroups[0].GroupId' --output text)
if [ "$security_group_identifier" = "None" ]; then
    security_group_identifier=$(aws ec2 create-security-group \
        --group-name "$security_group_name" \
        --description "Neural Nexus production: SSH from one administrator address only" \
        --vpc-id "$vpc_identifier" --query GroupId --output text)
    echo "Created security group $security_group_identifier"
fi
# Public traffic reaches the instance through the outbound Cloudflare tunnel and
# deploys through outbound Systems Manager, so SSH from one address is the only
# inbound rule. authorize-security-group-ingress fails when the rule already
# exists; the failure is expected on a second run.
aws ec2 authorize-security-group-ingress --group-id "$security_group_identifier" \
    --protocol tcp --port 22 --cidr "$ADMINISTRATOR_ADDRESS/32" >/dev/null 2>&1 ||
    echo "SSH rule for $ADMINISTRATOR_ADDRESS/32 already present (or not added; check the security group)."

# --- 3. Instance -------------------------------------------------------------
instance_identifier=$(aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=$instance_name" \
              "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[0].Instances[0].InstanceId' --output text)
if [ "$instance_identifier" = "None" ]; then
    image_identifier=$(aws ssm get-parameter --name "$ubuntu_image_parameter" \
        --query Parameter.Value --output text)
    user_data_file=$(mktemp)
    cat > "$user_data_file" <<'USER_DATA'
#!/bin/bash
apt-get update
apt-get install -y git
git clone https://github.com/efwoods/anubis.git /opt/anubis
bash /opt/anubis/deploy/ec2_bootstrap.sh > /var/log/anubis-bootstrap.log 2>&1
USER_DATA
    # CpuCredits=standard: a long image build slows down when the CPU credits
    # run out and never adds a surplus-credit charge.
    # --disable-api-termination: terminating the instance deletes the volume
    # that holds the production database, so termination needs a deliberate
    # extra step.
    instance_identifier=$(aws ec2 run-instances \
        --image-id "$image_identifier" \
        --instance-type "$instance_type" \
        --key-name "$key_pair_name" \
        --iam-instance-profile "Name=$instance_role_name" \
        --security-group-ids "$security_group_identifier" \
        --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$volume_size_gibibytes,\"VolumeType\":\"gp3\",\"Encrypted\":true,\"DeleteOnTermination\":true}}]" \
        --credit-specification CpuCredits=standard \
        --metadata-options HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=2 \
        --disable-api-termination \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$instance_name}]" \
        --user-data "file://$user_data_file" \
        --count 1 \
        --query 'Instances[0].InstanceId' --output text)
    rm -f "$user_data_file"
    echo "Launched instance $instance_identifier"
    aws ec2 wait instance-running --instance-ids "$instance_identifier"
else
    echo "Instance $instance_identifier already exists; not launching another instance."
fi
public_address=$(aws ec2 describe-instances --instance-ids "$instance_identifier" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

# --- 4. GitHub OpenID Connect provider and deploy role -----------------------
provider_arn="arn:aws:iam::$account_identifier:oidc-provider/$github_provider_host"
if ! aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$provider_arn" >/dev/null 2>&1; then
    aws iam create-open-id-connect-provider \
        --url "https://$github_provider_host" \
        --client-id-list sts.amazonaws.com \
        --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 >/dev/null
    echo "Created the GitHub OpenID Connect provider"
fi

trust_policy=$(cat <<TRUST_POLICY
{
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Principal": {"Federated": "$provider_arn"},
        "Action": "sts:AssumeRoleWithWebIdentity",
        "Condition": {
            "StringEquals": {
                "$github_provider_host:aud": "sts.amazonaws.com",
                "$github_provider_host:sub": [
                    "repo:efwoods/anubis:ref:refs/heads/main",
                    "repo:efwoods/anubis-customer-portal:ref:refs/heads/main"
                ]
            }
        }
    }]
}
TRUST_POLICY
)
if ! aws iam get-role --role-name "$deploy_role_name" >/dev/null 2>&1; then
    aws iam create-role --role-name "$deploy_role_name" \
        --assume-role-policy-document "$trust_policy" >/dev/null
    echo "Created role $deploy_role_name"
else
    aws iam update-assume-role-policy --role-name "$deploy_role_name" \
        --policy-document "$trust_policy"
fi
# The deploy role can run AWS-RunShellScript on the one production instance and
# read the outcome. The deploy role can do nothing else.
aws iam put-role-policy --role-name "$deploy_role_name" \
    --policy-name run-deploy-script \
    --policy-document "{
        \"Version\": \"2012-10-17\",
        \"Statement\": [
            {
                \"Effect\": \"Allow\",
                \"Action\": \"ssm:SendCommand\",
                \"Resource\": [
                    \"arn:aws:ec2:$region:$account_identifier:instance/$instance_identifier\",
                    \"arn:aws:ssm:$region::document/AWS-RunShellScript\"
                ]
            },
            {
                \"Effect\": \"Allow\",
                \"Action\": \"ssm:GetCommandInvocation\",
                \"Resource\": \"*\"
            }
        ]
    }"

cat <<SUMMARY

Done. Give these three values to whoever sets the GitHub secrets:

  EC2_INSTANCE_ID      $instance_identifier
  AWS_DEPLOY_ROLE_ARN  arn:aws:iam::$account_identifier:role/$deploy_role_name
  Public address       $public_address   (ssh ubuntu@$public_address)

The instance is still installing software. The bootstrap has finished when
/var/log/anubis-bootstrap.log on the instance ends with "Bootstrap finished."
SUMMARY
