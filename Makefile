GCP_INSTANCE ?= instance-20251215-164416
GCP_ZONE ?= europe-north1-a
GCP_PROJECT ?= spam-bots-481316
GCP_USER ?= gc_tech
REMOTE_DIR ?= repos/darknet-scraper

# Host alias written to ~/.ssh/config by `gcloud compute config-ssh`.
REMOTE_HOST = $(GCP_USER)@$(GCP_INSTANCE).$(GCP_ZONE).$(GCP_PROJECT)

.PHONY: sync-data db

# Pull the server's data/ folder; only new and changed files are copied and
# nothing local is deleted. config-ssh runs every time so the alias follows
# the VM's IP if it changes after a restart. Half-written .tmp files from
# the scraper's atomic writes are skipped.
sync-data:
	gcloud compute config-ssh --project=$(GCP_PROJECT) --quiet
	rsync -az --stats --exclude='.*.tmp' $(REMOTE_HOST):$(REMOTE_DIR)/data/ data/

# Load data/results/ into data/darknet.db. Re-runnable after every sync:
# unchanged CSVs are skipped and duplicate rows are never inserted.
db:
	uv run load-db
