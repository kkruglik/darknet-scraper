GCP_INSTANCE ?= instance-20251215-164416
GCP_ZONE ?= europe-north1-a
GCP_PROJECT ?= spam-bots-481316
GCP_USER ?= gc_tech
REMOTE_DIR ?= repos/darknet-scraper

# Host alias written to ~/.ssh/config by `gcloud compute config-ssh`.
REMOTE_HOST = $(GCP_USER)@$(GCP_INSTANCE).$(GCP_ZONE).$(GCP_PROJECT)

.PHONY: ssh-config sync-data sync-cache db

# Runs before every sync so the alias follows the VM's IP if it changes
# after a restart.
ssh-config:
	gcloud compute config-ssh --project=$(GCP_PROJECT) --quiet

# Pull data/results/: the per-shop CSVs, which is all `make db` reads.
# A few thousand files, so rsync is quick; only new and changed files are
# copied and nothing local is deleted. Half-written .tmp files from the
# scraper's atomic writes are skipped.
sync-data: ssh-config
	rsync -az --stats --exclude='.*.tmp' $(REMOTE_HOST):$(REMOTE_DIR)/data/results/ data/results/

# Pull data/cache/: the raw page JSON, 800k+ small files. rsync crawls on
# that many files, so it's streamed as one tar.gz over ssh instead (nothing
# is written on the server's nearly full disk). Copies everything each time
# and overwrites local copies of the same files.
sync-cache: ssh-config
	mkdir -p data
	ssh $(REMOTE_HOST) "tar czf - --exclude='.*.tmp' -C $(REMOTE_DIR)/data cache" | tar xzf - -C data

# Load data/results/ into data/darknet.db. Re-runnable after every sync:
# unchanged CSVs are skipped and duplicate rows are never inserted.
db:
	uv run load-db
