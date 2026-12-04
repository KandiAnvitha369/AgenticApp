#!/usr/bin/env bash
# =============================================================================
# deploy.sh — Build, push to ECR, and deploy all services to AWS ECS
# =============================================================================
# Prerequisites:
#   - AWS CLI v2 configured with correct credentials
#   - Docker installed and running (with buildx/amd64 support)
#   - ECS cluster, services, CloudWatch log groups, SSM parameters, and EFS set up
# =============================================================================

set -euo pipefail

# ---- Configuration ----
AWS_ACCOUNT_ID="377074487303"
AWS_REGION="ap-southeast-2"
ECS_CLUSTER="rag-chatbot-cluster"

WEB_REPO="rag-chatbot"
WORKER_REPO="rag-chatbot-worker"
EMBEDDING_REPO="rag-chatbot-embedding"
FRONTEND_REPO="rag-chatbot-frontend"

WEB_SERVICE="rag-chatbot-web-svc"
WORKER_SERVICE="rag-chatbot-worker-svc"
EMBEDDING_SERVICE="rag-chatbot-embedding-svc"
FRONTEND_SERVICE="rag-chatbot-frontend-svc"

# Set VITE_API_URL to your deployed Backend ALB/API URL before running:
VITE_API_URL="${VITE_API_URL:-http://localhost:8000}"

ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INFRA_DIR="${SCRIPT_DIR}/infra/ecs"

ensure_ecr_repo() {
  local repo="$1"
  if ! aws ecr describe-repositories --repository-names "${repo}" --region "${AWS_REGION}" >/dev/null 2>&1; then
    echo "  -> Creating ECR repository '${repo}'..."
    aws ecr create-repository --repository-name "${repo}" --region "${AWS_REGION}" >/dev/null
  fi
}

echo "============================================="
echo " RAG Chatbot — ECR Build & ECS Deployment"
echo "============================================="

# ---- Step 1: Authenticate Docker with ECR ----
echo ""
echo "[1/6] Authenticating Docker with ECR (${ECR_REGISTRY})..."
aws ecr get-login-password --region "${AWS_REGION}" \
  | docker login --username AWS --password-stdin "${ECR_REGISTRY}"

# ---- Step 2: Ensure ECR repositories exist ----
echo ""
echo "[2/6] Verifying ECR repositories..."
for repo in "${WEB_REPO}" "${WORKER_REPO}" "${EMBEDDING_REPO}" "${FRONTEND_REPO}"; do
  ensure_ecr_repo "${repo}"
done

# ---- Step 3: Build Docker images for linux/amd64 ----
echo ""
echo "[3/6] Building Docker images..."
docker build --platform linux/amd64 -t "${ECR_REGISTRY}/${WEB_REPO}:latest" "${SCRIPT_DIR}/backend"
docker build --platform linux/amd64 -t "${ECR_REGISTRY}/${WORKER_REPO}:latest" "${SCRIPT_DIR}/consumer"
docker build --platform linux/amd64 -t "${ECR_REGISTRY}/${EMBEDDING_REPO}:latest" "${SCRIPT_DIR}/services/embedding-service"
docker build --platform linux/amd64 --build-arg "VITE_API_URL=${VITE_API_URL}" -t "${ECR_REGISTRY}/${FRONTEND_REPO}:latest" "${SCRIPT_DIR}/frontend"

# ---- Step 4: Push images to ECR ----
echo ""
echo "[4/6] Pushing images to ECR..."
docker push "${ECR_REGISTRY}/${WEB_REPO}:latest"
docker push "${ECR_REGISTRY}/${WORKER_REPO}:latest"
docker push "${ECR_REGISTRY}/${EMBEDDING_REPO}:latest"
docker push "${ECR_REGISTRY}/${FRONTEND_REPO}:latest"

# ---- Step 5: Register ECS Task Definitions ----
echo ""
echo "[5/6] Registering ECS task definitions..."
for td in task-def-embedding.json task-def-web.json task-def-worker.json task-def-frontend.json; do
  echo "  -> Registering ${td}..."
  aws ecs register-task-definition \
    --cli-input-json "file://${INFRA_DIR}/${td}" \
    --region "${AWS_REGION}" >/dev/null
done

# ---- Step 6: Update ECS Services ----
echo ""
echo "[6/6] Updating ECS services..."
aws ecs update-service --cluster "${ECS_CLUSTER}" --service "${EMBEDDING_SERVICE}" --task-definition rag-chatbot-embedding --force-new-deployment --region "${AWS_REGION}" >/dev/null
aws ecs update-service --cluster "${ECS_CLUSTER}" --service "${WEB_SERVICE}" --task-definition rag-chatbot-web --force-new-deployment --region "${AWS_REGION}" >/dev/null
aws ecs update-service --cluster "${ECS_CLUSTER}" --service "${WORKER_SERVICE}" --task-definition rag-chatbot-worker --force-new-deployment --region "${AWS_REGION}" >/dev/null
aws ecs update-service --cluster "${ECS_CLUSTER}" --service "${FRONTEND_SERVICE}" --task-definition rag-chatbot-frontend --force-new-deployment --region "${AWS_REGION}" >/dev/null

echo "  Waiting for services to stabilize..."
aws ecs wait services-stable \
  --cluster "${ECS_CLUSTER}" \
  --services "${EMBEDDING_SERVICE}" "${WEB_SERVICE}" "${WORKER_SERVICE}" "${FRONTEND_SERVICE}" \
  --region "${AWS_REGION}"

echo ""
echo "============================================="
echo " Deployment complete!"
echo "============================================="
