// InvestOPak Client Authentication Helper (PostgreSQL-backed /api/auth/*)
(function () {
    const AUTH_CACHE_KEY = 'investopak_auth_user';

    function getCachedUser() {
        try {
            const raw = sessionStorage.getItem(AUTH_CACHE_KEY);
            return raw ? JSON.parse(raw) : null;
        } catch (_) {
            return null;
        }
    }

    function setCachedUser(user) {
        try {
            if (user) {
                sessionStorage.setItem(AUTH_CACHE_KEY, JSON.stringify(user));
            } else {
                sessionStorage.removeItem(AUTH_CACHE_KEY);
            }
        } catch (_) {}
    }

    async function fetchMe() {
        try {
            const res = await fetch('/api/auth/me', {
                method: 'GET',
                credentials: 'same-origin',
                headers: { 'Accept': 'application/json' },
            });
            if (!res.ok) {
                setCachedUser(null);
                return null;
            }
            const data = await res.json();
            const user = data && data.authenticated ? data.user : null;
            setCachedUser(user);
            return user;
        } catch (_) {
            return null;
        }
    }

    async function logout(redirectUrl) {
        try {
            await fetch('/api/auth/logout', {
                method: 'POST',
                credentials: 'same-origin',
            });
        } catch (_) {}
        setCachedUser(null);
        if (redirectUrl) {
            window.location.href = redirectUrl;
        } else {
            window.location.reload();
        }
    }

    function showBanner(el, message, type) {
        if (!el) return;
        el.textContent = message;
        el.className = 'auth-alert ' + (type === 'success' ? 'auth-alert-success' : 'auth-alert-error');
        el.style.display = 'flex';
    }

    function hideBanner(el) {
        if (!el) return;
        el.style.display = 'none';
        el.textContent = '';
    }

    function bindPasswordToggles() {
        document.querySelectorAll('.pw-toggle-btn').forEach((btn) => {
            btn.addEventListener('click', () => {
                const targetId = btn.getAttribute('data-target');
                const input = document.getElementById(targetId);
                if (!input) return;
                const isHidden = input.type === 'password';
                input.type = isHidden ? 'text' : 'password';
                const icon = btn.querySelector('i');
                if (icon) {
                    icon.classList.toggle('fa-eye', !isHidden);
                    icon.classList.toggle('fa-eye-slash', isHidden);
                }
            });
        });
    }

    function evaluatePasswordStrength(pw) {
        let score = 0;
        const hasLen = pw.length >= 8;
        const hasLetter = /[A-Za-z]/.test(pw);
        const hasNum = /\d/.test(pw);
        const hasSpecialOrUpper = (/[^A-Za-z0-9]/.test(pw) || (/[A-Z]/.test(pw) && /[a-z]/.test(pw))) && pw.length >= 10;
        if (hasLen) score++;
        if (hasLetter) score++;
        if (hasNum) score++;
        if (hasSpecialOrUpper) score++;
        return { score, hasLen, hasLetter, hasNum };
    }

    function initLoginPage() {
        const form = document.getElementById('login-form');
        if (!form) return;

        bindPasswordToggles();

        const alertEl = document.getElementById('auth-alert');
        const submitBtn = document.getElementById('login-submit');
        const emailInput = document.getElementById('email');
        const passwordInput = document.getElementById('password');
        const rememberInput = document.getElementById('remember-me');
        const recaptchaWrap = document.getElementById('recaptcha-wrap');
        const recaptchaContainer = document.getElementById('recaptcha-container');

        let recaptchaEnabled = false;
        let recaptchaWidgetId = null;

        function resetRecaptcha() {
            if (recaptchaEnabled && recaptchaWidgetId !== null && window.grecaptcha) {
                try { window.grecaptcha.reset(recaptchaWidgetId); } catch (_) {}
            }
        }

        // Load public auth config and render Google reCAPTCHA v2 checkbox if enabled on server
        fetch('/api/auth/config', { method: 'GET', cache: 'no-store' })
            .then((r) => (r.ok ? r.json() : null))
            .then((cfg) => {
                if (!cfg || !cfg.recaptcha_enabled || !cfg.recaptcha_site_key || !recaptchaContainer) return;
                recaptchaEnabled = true;
                if (recaptchaWrap) recaptchaWrap.style.display = 'block';

                const renderWidget = () => {
                    if (!window.grecaptcha || typeof window.grecaptcha.render !== 'function') return;
                    if (recaptchaWidgetId !== null) return;
                    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
                    recaptchaWidgetId = window.grecaptcha.render(recaptchaContainer, {
                        sitekey: cfg.recaptcha_site_key,
                        theme: isDark ? 'dark' : 'light',
                    });
                };

                if (window.grecaptcha && typeof window.grecaptcha.render === 'function') {
                    renderWidget();
                } else {
                    window.__investopakRecaptchaReady = renderWidget;
                    if (!document.getElementById('google-recaptcha-script')) {
                        const s = document.createElement('script');
                        s.id = 'google-recaptcha-script';
                        s.src = 'https://www.google.com/recaptcha/api.js?onload=__investopakRecaptchaReady&render=explicit';
                        s.async = true;
                        s.defer = true;
                        document.head.appendChild(s);
                    }
                }
            })
            .catch(() => {});

        // If already signed in, show quick banner or proceed smoothly
        fetchMe().then((user) => {
            if (user) {
                showBanner(alertEl, `Already signed in as ${user.full_name} (${user.email}). Redirecting…`, 'success');
                setTimeout(() => { window.location.href = 'dashboard.html'; }, 700);
            }
        });

        form.addEventListener('submit', async (e) => {
            e.preventDefault();
            hideBanner(alertEl);

            const email = (emailInput.value || '').trim();
            const password = passwordInput.value || '';
            const remember_me = !!(rememberInput && rememberInput.checked);

            if (!email || !password) {
                showBanner(alertEl, 'Please enter both your email address and password.', 'error');
                return;
            }

            let recaptcha_token = null;
            if (recaptchaEnabled) {
                if (!window.grecaptcha || recaptchaWidgetId === null) {
                    showBanner(alertEl, 'reCAPTCHA is still loading. Please wait a moment and try again.', 'error');
                    return;
                }
                recaptcha_token = window.grecaptcha.getResponse(recaptchaWidgetId) || '';
                if (!recaptcha_token) {
                    showBanner(alertEl, 'Please complete the "I\'m not a robot" verification before signing in.', 'error');
                    return;
                }
            }

            const origHtml = submitBtn.innerHTML;
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<i class="fas fa-circle-notch fa-spin"></i> Signing In…';

            try {
                const res = await fetch('/api/auth/login', {
                    method: 'POST',
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email, password, remember_me, recaptcha_token }),
                });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    const detail = typeof data.detail === 'string'
                        ? data.detail
                        : 'Sign in failed. Please check your credentials.';
                    showBanner(alertEl, detail, 'error');
                    resetRecaptcha();
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = origHtml;
                    return;
                }
                setCachedUser(data.user || null);
                showBanner(alertEl, `Welcome back, ${(data.user && data.user.full_name) || 'Investor'}! Redirecting to terminal…`, 'success');
                const next = new URLSearchParams(window.location.search).get('next') || 'dashboard.html';
                const safeNext = /^[A-Za-z0-9_\-./]+$/.test(next) && !next.startsWith('//') ? next : 'dashboard.html';
                setTimeout(() => { window.location.href = safeNext; }, 500);
            } catch (_) {
                showBanner(alertEl, 'Unable to reach InvestOPak server. Please make sure the backend is running.', 'error');
                resetRecaptcha();
                submitBtn.disabled = false;
                submitBtn.innerHTML = origHtml;
            }
        });
    }

    function initSignupPage() {
        const form = document.getElementById('signup-form');
        if (!form) return;

        bindPasswordToggles();

        const alertEl = document.getElementById('auth-alert');
        const submitBtn = document.getElementById('signup-submit');
        const nameInput = document.getElementById('name');
        const emailInput = document.getElementById('email');
        const passwordInput = document.getElementById('password');
        const confirmInput = document.getElementById('confirm-password');
        const profileInput = document.getElementById('experience');
        const termsInput = document.getElementById('terms-agree');

        const strengthBars = document.querySelectorAll('.pw-bar');
        const strengthLabel = document.getElementById('pw-strength-label');
        const reqLen = document.getElementById('req-len');
        const reqLetter = document.getElementById('req-letter');
        const reqNum = document.getElementById('req-num');

        function updateStrengthUI() {
            const pw = passwordInput.value || '';
            const st = evaluatePasswordStrength(pw);
            const colors = ['#ef4444', '#f59e0b', '#3b82f6', '#10b981'];
            const labels = ['Too weak', 'Weak', 'Good', 'Strong'];
            strengthBars.forEach((bar, i) => {
                bar.style.background = i < st.score ? colors[Math.max(0, st.score - 1)] : 'var(--border-color)';
            });
            if (strengthLabel) {
                strengthLabel.textContent = pw.length ? labels[Math.max(0, st.score - 1)] : 'Enter password';
                strengthLabel.style.color = pw.length ? colors[Math.max(0, st.score - 1)] : 'var(--text-muted)';
            }
            if (reqLen) reqLen.classList.toggle('met', st.hasLen);
            if (reqLetter) reqLetter.classList.toggle('met', st.hasLetter);
            if (reqNum) reqNum.classList.toggle('met', st.hasNum);
        }

        if (passwordInput) {
            passwordInput.addEventListener('input', updateStrengthUI);
        }

        form.addEventListener('submit', async (e) => {
            e.preventDefault();
            hideBanner(alertEl);

            const full_name = (nameInput.value || '').trim();
            const email = (emailInput.value || '').trim();
            const password = passwordInput.value || '';
            const confirm = confirmInput ? (confirmInput.value || '') : password;
            const investor_profile = profileInput ? profileInput.value : 'Retail Investor';

            if (full_name.length < 2) {
                showBanner(alertEl, 'Please enter your full name (at least 2 characters).', 'error');
                return;
            }
            const st = evaluatePasswordStrength(password);
            if (!st.hasLen || !st.hasLetter || !st.hasNum) {
                showBanner(alertEl, 'Password must be at least 8 characters and include both a letter and a number.', 'error');
                return;
            }
            if (password !== confirm) {
                showBanner(alertEl, 'Passwords do not match. Please re-enter.', 'error');
                return;
            }
            if (termsInput && !termsInput.checked) {
                showBanner(alertEl, 'Please accept the Terms of Service and Disclaimer to continue.', 'error');
                return;
            }

            const origHtml = submitBtn.innerHTML;
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<i class="fas fa-circle-notch fa-spin"></i> Creating Account…';

            try {
                const res = await fetch('/api/auth/register', {
                    method: 'POST',
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ full_name, email, password, investor_profile, remember_me: true }),
                });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    const detail = typeof data.detail === 'string'
                        ? data.detail
                        : 'Could not create account. Please verify your details.';
                    showBanner(alertEl, detail, 'error');
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = origHtml;
                    return;
                }
                setCachedUser(data.user || null);
                showBanner(alertEl, 'Account created! Taking you to the InvestOPak terminal…', 'success');
                setTimeout(() => { window.location.href = 'dashboard.html'; }, 600);
            } catch (_) {
                showBanner(alertEl, 'Unable to reach InvestOPak server. Please check that the backend is running.', 'error');
                submitBtn.disabled = false;
                submitBtn.innerHTML = origHtml;
            }
        });
    }

    function initForgotPasswordPage() {
        const reqForm = document.getElementById('forgot-request-form');
        const confirmForm = document.getElementById('reset-confirm-form');
        if (!reqForm || !confirmForm) return;

        bindPasswordToggles();

        const alertEl = document.getElementById('auth-alert');
        const subtitleEl = document.getElementById('reset-subtitle');
        const emailInput = document.getElementById('forgot-email');
        const reqBtn = document.getElementById('forgot-request-submit');

        const demoBox = document.getElementById('demo-code-box');
        const demoCodeVal = document.getElementById('demo-code-value');
        const demoCodeFill = document.getElementById('demo-code-fill');

        const codeInput = document.getElementById('reset-code');
        const newPwInput = document.getElementById('reset-new-password');
        const confirmPwInput = document.getElementById('reset-confirm-password');
        const confirmBtn = document.getElementById('reset-confirm-submit');

        const strengthBars = document.querySelectorAll('.pw-bar');
        const strengthLabel = document.getElementById('pw-strength-label');
        const reqLen = document.getElementById('req-len');
        const reqLetter = document.getElementById('req-letter');
        const reqNum = document.getElementById('req-num');

        function updateStrengthUI() {
            const pw = (newPwInput && newPwInput.value) || '';
            const st = evaluatePasswordStrength(pw);
            const colors = ['#ef4444', '#f59e0b', '#3b82f6', '#10b981'];
            const labels = ['Too weak', 'Weak', 'Good', 'Strong'];
            strengthBars.forEach((bar, i) => {
                bar.style.background = i < st.score ? colors[Math.max(0, st.score - 1)] : 'var(--border-color)';
            });
            if (strengthLabel) {
                strengthLabel.textContent = pw.length ? labels[Math.max(0, st.score - 1)] : 'Enter password';
                strengthLabel.style.color = pw.length ? colors[Math.max(0, st.score - 1)] : 'var(--text-muted)';
            }
            if (reqLen) reqLen.classList.toggle('met', st.hasLen);
            if (reqLetter) reqLetter.classList.toggle('met', st.hasLetter);
            if (reqNum) reqNum.classList.toggle('met', st.hasNum);
        }

        if (newPwInput) {
            newPwInput.addEventListener('input', updateStrengthUI);
        }

        if (demoCodeFill && codeInput && demoCodeVal) {
            demoCodeFill.addEventListener('click', () => {
                codeInput.value = (demoCodeVal.textContent || '').trim();
                if (newPwInput) newPwInput.focus();
            });
        }

        // Pre-fill email if passed via query string
        const qEmail = new URLSearchParams(window.location.search).get('email');
        if (qEmail && emailInput) emailInput.value = qEmail;

        reqForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            hideBanner(alertEl);
            if (demoBox) demoBox.style.display = 'none';

            const email = (emailInput.value || '').trim();
            if (!email) {
                showBanner(alertEl, 'Please enter your registered email address.', 'error');
                return;
            }

            const origHtml = reqBtn.innerHTML;
            reqBtn.disabled = true;
            reqBtn.innerHTML = '<i class="fas fa-circle-notch fa-spin"></i> Generating Code…';

            try {
                const res = await fetch('/api/auth/forgot-password', {
                    method: 'POST',
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email }),
                });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    const detail = typeof data.detail === 'string'
                        ? data.detail
                        : 'Could not generate a reset code. Please check your email.';
                    showBanner(alertEl, detail, 'error');
                    reqBtn.disabled = false;
                    reqBtn.innerHTML = origHtml;
                    return;
                }

                showBanner(alertEl, data.message || 'Reset code generated.', 'success');
                if (subtitleEl) {
                    subtitleEl.textContent = 'Enter your 6-digit reset code and choose a new password.';
                }
                if (data.demo_reset_code && demoBox && demoCodeVal) {
                    demoCodeVal.textContent = data.demo_reset_code;
                    demoBox.style.display = 'block';
                }
                confirmForm.style.display = 'block';
                reqBtn.disabled = false;
                reqBtn.innerHTML = '<i class="fas fa-rotate-right"></i> Resend Reset Code';
                if (codeInput) codeInput.focus();
            } catch (_) {
                showBanner(alertEl, 'Unable to reach InvestOPak server. Please ensure the backend is running.', 'error');
                reqBtn.disabled = false;
                reqBtn.innerHTML = origHtml;
            }
        });

        confirmForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            hideBanner(alertEl);

            const email = (emailInput.value || '').trim();
            const reset_code = (codeInput.value || '').trim();
            const new_password = newPwInput.value || '';
            const confirm_pw = confirmPwInput ? (confirmPwInput.value || '') : new_password;

            if (!email || !reset_code) {
                showBanner(alertEl, 'Please enter both your email and 6-digit reset code.', 'error');
                return;
            }
            const st = evaluatePasswordStrength(new_password);
            if (!st.hasLen || !st.hasLetter || !st.hasNum) {
                showBanner(alertEl, 'New password must be at least 8 characters and include a letter and a number.', 'error');
                return;
            }
            if (new_password !== confirm_pw) {
                showBanner(alertEl, 'Passwords do not match. Please re-enter.', 'error');
                return;
            }

            const origHtml = confirmBtn.innerHTML;
            confirmBtn.disabled = true;
            confirmBtn.innerHTML = '<i class="fas fa-circle-notch fa-spin"></i> Updating Password…';

            try {
                const res = await fetch('/api/auth/reset-password', {
                    method: 'POST',
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ email, reset_code, new_password }),
                });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    const detail = typeof data.detail === 'string'
                        ? data.detail
                        : 'Could not reset password. Please check your code.';
                    showBanner(alertEl, detail, 'error');
                    confirmBtn.disabled = false;
                    confirmBtn.innerHTML = origHtml;
                    return;
                }
                setCachedUser(null);
                if (demoBox) demoBox.style.display = 'none';
                showBanner(alertEl, data.message || 'Password reset! Redirecting to Sign In…', 'success');
                setTimeout(() => { window.location.href = 'login.html'; }, 1200);
            } catch (_) {
                showBanner(alertEl, 'Unable to reach InvestOPak server.', 'error');
                confirmBtn.disabled = false;
                confirmBtn.innerHTML = origHtml;
            }
        });
    }

    function initProfilePage() {
        const manageGrid = document.getElementById('profile-manage-grid');
        const editForm = document.getElementById('profile-edit-form');
        const pwForm = document.getElementById('profile-pw-form');
        if (!manageGrid || !editForm || !pwForm) return;

        bindPasswordToggles();

        const editAlert = document.getElementById('profile-edit-alert');
        const pwAlert = document.getElementById('profile-pw-alert');
        const nameInput = document.getElementById('edit-full-name');
        const profSelect = document.getElementById('edit-investor-profile');
        const editBtn = document.getElementById('profile-edit-submit');

        const curPwInput = document.getElementById('cur-password');
        const newPwInput = document.getElementById('new-password');
        const confirmPwInput = document.getElementById('confirm-new-password');
        const pwBtn = document.getElementById('profile-pw-submit');

        fetchMe().then((user) => {
            if (!user) {
                manageGrid.style.display = 'none';
                return;
            }
            manageGrid.style.display = 'grid';
            if (nameInput) nameInput.value = user.full_name || '';
            if (profSelect && user.investor_profile) {
                const match = Array.from(profSelect.options).some((o) => o.value === user.investor_profile);
                if (match) profSelect.value = user.investor_profile;
            }
        });

        editForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            hideBanner(editAlert);

            const full_name = (nameInput.value || '').trim();
            const investor_profile = profSelect ? profSelect.value : 'Retail Investor';
            if (full_name.length < 2) {
                showBanner(editAlert, 'Full name must be at least 2 characters.', 'error');
                return;
            }

            const origHtml = editBtn.innerHTML;
            editBtn.disabled = true;
            editBtn.innerHTML = '<i class="fas fa-circle-notch fa-spin"></i> Saving…';

            try {
                const res = await fetch('/api/auth/profile', {
                    method: 'PUT',
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ full_name, investor_profile }),
                });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    showBanner(editAlert, data.detail || 'Could not update profile.', 'error');
                    editBtn.disabled = false;
                    editBtn.innerHTML = origHtml;
                    return;
                }
                if (data.user) {
                    setCachedUser(data.user);
                    const pName = document.getElementById('profile-name');
                    const pAv = document.getElementById('profile-avatar');
                    const pBadge = document.getElementById('profile-badge');
                    if (pName) pName.textContent = data.user.full_name;
                    if (pAv) pAv.textContent = data.user.initials || 'IN';
                    if (pBadge) pBadge.textContent = data.user.investor_profile || 'Retail Investor';
                    const navSpan = document.querySelector('.top-nav .user-profile span');
                    const navAv = document.querySelector('.top-nav .user-profile .avatar');
                    if (navSpan) navSpan.textContent = data.user.full_name;
                    if (navAv) navAv.textContent = data.user.initials || 'IN';
                }
                showBanner(editAlert, 'Profile changes saved.', 'success');
                editBtn.disabled = false;
                editBtn.innerHTML = origHtml;
            } catch (_) {
                showBanner(editAlert, 'Unable to reach InvestOPak server.', 'error');
                editBtn.disabled = false;
                editBtn.innerHTML = origHtml;
            }
        });

        pwForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            hideBanner(pwAlert);

            const current_password = curPwInput.value || '';
            const new_password = newPwInput.value || '';
            const confirm_pw = confirmPwInput.value || '';

            if (!current_password) {
                showBanner(pwAlert, 'Please enter your current password.', 'error');
                return;
            }
            const st = evaluatePasswordStrength(new_password);
            if (!st.hasLen || !st.hasLetter || !st.hasNum) {
                showBanner(pwAlert, 'New password must be at least 8 characters with a letter and a number.', 'error');
                return;
            }
            if (new_password !== confirm_pw) {
                showBanner(pwAlert, 'New passwords do not match.', 'error');
                return;
            }

            const origHtml = pwBtn.innerHTML;
            pwBtn.disabled = true;
            pwBtn.innerHTML = '<i class="fas fa-circle-notch fa-spin"></i> Updating…';

            try {
                const res = await fetch('/api/auth/profile', {
                    method: 'PUT',
                    credentials: 'same-origin',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ current_password, new_password }),
                });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    showBanner(pwAlert, data.detail || 'Could not update password.', 'error');
                    pwBtn.disabled = false;
                    pwBtn.innerHTML = origHtml;
                    return;
                }
                curPwInput.value = '';
                newPwInput.value = '';
                confirmPwInput.value = '';
                showBanner(pwAlert, 'Password updated successfully.', 'success');
                pwBtn.disabled = false;
                pwBtn.innerHTML = origHtml;
            } catch (_) {
                showBanner(pwAlert, 'Unable to reach InvestOPak server.', 'error');
                pwBtn.disabled = false;
                pwBtn.innerHTML = origHtml;
            }
        });
    }

    window.InvestOPakAuth = {
        fetchMe,
        getCachedUser,
        logout,
        initLoginPage,
        initSignupPage,
        initForgotPasswordPage,
        initProfilePage,
    };

    document.addEventListener('DOMContentLoaded', () => {
        initLoginPage();
        initSignupPage();
        initForgotPasswordPage();
        initProfilePage();
    });
})();
