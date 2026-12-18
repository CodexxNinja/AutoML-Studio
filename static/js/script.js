const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('file');
const dropZoneText = document.getElementById('dropZoneText');
const uploadClientError = document.getElementById('uploadClientError');
const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;

if (dropZone && fileInput) {
    const defaultDropText = dropZoneText.textContent;
    const clearUploadError = () => {
        if (uploadClientError) {
            uploadClientError.hidden = true;
            uploadClientError.textContent = '';
        }
    };

    const showUploadError = (msg) => {
        if (uploadClientError) {
            uploadClientError.textContent = msg;
            uploadClientError.hidden = false;
        }
    };

    window.addEventListener('pageshow', () => {
        fileInput.value = '';
        dropZoneText.textContent = defaultDropText;
        clearUploadError();
    });

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            updateFileName();
        }
    });

    fileInput.addEventListener('change', updateFileName);

    function updateFileName() {
        if (fileInput.files.length) {
            const file = fileInput.files[0];
            const sizeMB = file.size / (1024 * 1024);
            if (file.size > MAX_UPLOAD_BYTES) {
                showUploadError(`"${file.name}" is ${sizeMB.toFixed(1)} MB. Maximum allowed file size is 15 MB.`);
                fileInput.value = '';
                dropZoneText.textContent = defaultDropText;
                return;
            }
            clearUploadError();
            const sizeKB = (file.size / 1024).toFixed(1);
            dropZoneText.textContent = `${file.name} (${sizeKB} KB)`;
        }
    }

    const uploadForm = fileInput.closest('form');
    if (uploadForm) {
        uploadForm.addEventListener('submit', (e) => {
            if (fileInput.files.length && fileInput.files[0].size > MAX_UPLOAD_BYTES) {
                e.preventDefault();
                const sizeMB = (fileInput.files[0].size / (1024 * 1024)).toFixed(1);
                showUploadError(`"${fileInput.files[0].name}" is ${sizeMB} MB. Maximum allowed file size is 15 MB.`);
            }
        });
    }
}

// Column filter on configure page
const columnSearch = document.getElementById('columnSearch');
const columnsTable = document.getElementById('columnsTable');

if (columnSearch && columnsTable) {
    columnSearch.addEventListener('input', () => {
        const query = columnSearch.value.trim().toLowerCase();
        const rows = columnsTable.querySelectorAll('tbody tr');
        rows.forEach((row) => {
            const colName = row.cells[0]?.textContent.toLowerCase() || '';
            row.style.display = colName.includes(query) ? '' : 'none';
        });
    });
}

// Chart lightbox
const chartModal = document.getElementById('chartModal');
const chartModalImg = document.getElementById('chartModalImg');
const chartModalTitle = document.getElementById('chartModalTitle');
const chartModalClose = document.getElementById('chartModalClose');
const chartModalBtn = document.getElementById('chartModalBtn');

if (chartModal) {
    document.querySelectorAll('.chart-zoomable').forEach((img) => {
        img.addEventListener('click', () => {
            chartModalImg.src = img.src;
            chartModalImg.alt = img.alt;
            chartModalTitle.textContent = img.alt;
            chartModal.hidden = false;
        });
    });

    const closeModal = () => {
        chartModal.hidden = true;
        chartModalImg.src = '';
    };

    chartModalClose?.addEventListener('click', closeModal);
    chartModalBtn?.addEventListener('click', closeModal);
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !chartModal.hidden) closeModal();
    });
}

// Copy code snippet
document.querySelectorAll('.copy-code-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
        const targetId = btn.getAttribute('data-copy-target');
        const codeEl = document.getElementById(targetId);
        if (!codeEl) return;

        const text = codeEl.textContent;
        try {
            await navigator.clipboard.writeText(text);
        } catch {
            const ta = document.createElement('textarea');
            ta.value = text;
            document.body.appendChild(ta);
            ta.select();
            document.execCommand('copy');
            document.body.removeChild(ta);
        }

        const original = btn.textContent;
        btn.textContent = 'Copied';
        btn.classList.add('is-copied');
        setTimeout(() => {
            btn.textContent = original;
            btn.classList.remove('is-copied');
        }, 1800);
    });
});

// Download Report dropdown
const reportDropdown = document.getElementById('reportDropdown');
const reportDropdownBtn = document.getElementById('reportDropdownBtn');
const reportDropdownMenu = document.getElementById('reportDropdownMenu');

if (reportDropdown && reportDropdownBtn && reportDropdownMenu) {
    const setOpen = (open) => {
        reportDropdownMenu.hidden = !open;
        reportDropdownBtn.setAttribute('aria-expanded', String(open));
    };

    reportDropdownBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        setOpen(reportDropdownMenu.hidden);
    });

    reportDropdownMenu.querySelectorAll('a').forEach((link) => {
        link.addEventListener('click', () => setOpen(false));
    });

    document.addEventListener('click', (e) => {
        if (!reportDropdown.contains(e.target)) setOpen(false);
    });

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') setOpen(false);
    });
}

// Scroll & Stagger Reveal + Item Cascades + Counter Roll-up
const revealTargets = document.querySelectorAll(
    '.showcase-card, .spec-item, .surface.panel, .winner-card, .code-box'
);

if (revealTargets.length) {
    revealTargets.forEach((el, idx) => {
        el.classList.add('reveal-item');
        el.style.setProperty('--reveal-delay', `${Math.min(idx % 6, 5) * 65}ms`);
    });

    if ('IntersectionObserver' in window) {
        const observer = new IntersectionObserver(
            (entries, obs) => {
                entries.forEach((entry) => {
                    if (entry.isIntersecting) {
                        entry.target.classList.add('is-visible');
                        obs.unobserve(entry.target);
                    }
                });
            },
            { threshold: 0.06, rootMargin: '0px 0px -20px 0px' }
        );

        revealTargets.forEach((el) => {
            if (el.getBoundingClientRect().top < window.innerHeight) {
                requestAnimationFrame(() => el.classList.add('is-visible'));
            } else {
                observer.observe(el);
            }
        });
    } else {
        revealTargets.forEach((el) => el.classList.add('is-visible'));
    }
}

document.querySelectorAll('.insights-list, .charts-grid, .report-list, .studio-table tbody').forEach((group) => {
    Array.from(group.children).forEach((child, idx) => {
        child.style.setProperty('--item-delay', `${Math.min(idx, 10) * 45}ms`);
    });
});

// Numeric counter roll-up for KPI chips and winner score
const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
if (!prefersReduced) {
    document.querySelectorAll('.kpi-value, .winner-metric-val').forEach((el) => {
        const raw = el.textContent.trim();
        const match = raw.match(/^(-?\d+(?:\.\d+)?)(%?)$/);
        if (!match) return;

        const target = parseFloat(match[1]);
        const suffix = match[2];
        const decimals = (match[1].split('.')[1] || '').length;
        const duration = 550;
        const start = performance.now();

        const tick = (now) => {
            const progress = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = target * eased;
            el.textContent = `${current.toFixed(decimals)}${suffix}`;
            if (progress < 1) {
                requestAnimationFrame(tick);
            } else {
                el.textContent = raw;
            }
        };

        requestAnimationFrame(tick);
    });
}

// Loading state on form submit
document.querySelectorAll('form').forEach((form) => {
    form.addEventListener('submit', (e) => {
        if (e.defaultPrevented) return;
        const btn = form.querySelector('button[type="submit"][data-loading-text]');
        if (btn) {
            btn.disabled = true;
            btn.classList.add('is-loading');
            btn.textContent = btn.getAttribute('data-loading-text');
        }
    });
});
