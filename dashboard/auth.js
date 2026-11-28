// ==========================================
// NIDS AUTHENTICATION SYSTEM
// ==========================================

"use strict";


// ==========================================
// DISPLAY AUTHENTICATION MESSAGES
// ==========================================

function showMessage(message, type = "error") {

    const container = document.getElementById(
        "auth-message"
    );

    if (!container) {
        return;
    }

    container.textContent = message;

    container.className =
        "auth-message " + type;

}


// ==========================================
// CLEAR AUTHENTICATION MESSAGES
// ==========================================

function clearMessage() {

    const container = document.getElementById(
        "auth-message"
    );

    if (!container) {
        return;
    }

    container.textContent = "";

    container.className = "auth-message";

}


// ==========================================
// PASSWORD VISIBILITY
// ==========================================

document.querySelectorAll(
    ".password-toggle"
).forEach(button => {

    button.setAttribute(
        "aria-pressed",
        "false"
    );

    button.addEventListener("click", () => {

        const targetId = button.dataset.target;

        const input = document.getElementById(
            targetId
        );

        if (!input) {
            return;
        }

        const showPassword =
            input.type === "password";

        input.type = showPassword
            ? "text"
            : "password";

        button.textContent = showPassword
            ? "Hide"
            : "Show";

        button.setAttribute(
            "aria-pressed",
            String(showPassword)
        );

    });

});


// ==========================================
// GET CSRF SECURITY TOKEN
// ==========================================

async function getCsrfToken() {

    const response = await fetch(
        "/api/auth/csrf",
        {
            method: "GET",
            credentials: "same-origin",
            cache: "no-store"
        }
    );

    if (!response.ok) {

        throw new Error(
            "Unable to initialize security token."
        );

    }

    const data = await response.json();

    if (!data.csrf_token) {

        throw new Error(
            "Security token is missing."
        );

    }

    return data.csrf_token;

}


// ==========================================
// AUTHENTICATION API REQUEST
// ==========================================

async function authRequest(endpoint, payload) {

    const csrfToken = await getCsrfToken();

    const response = await fetch(endpoint, {

        method: "POST",

        credentials: "same-origin",

        headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": csrfToken
        },

        body: JSON.stringify(payload)

    });

    let data;

    try {

        data = await response.json();

    } catch {

        throw new Error(
            "Invalid response from the server."
        );

    }

    if (
        !response.ok ||
        data.status !== "success"
    ) {

        throw new Error(
            data.message ||
            "Authentication failed."
        );

    }

    return data;

}


// ==========================================
// BUTTON LOADING STATE
// ==========================================

function setLoading(
    button,
    loading,
    loadingText,
    defaultText
) {

    if (!button) {
        return;
    }

    button.disabled = loading;

    button.textContent = loading
        ? loadingText
        : defaultText;

}


// ==========================================
// LOGIN FUNCTIONALITY
// ==========================================

const loginForm = document.getElementById(
    "login-form"
);

if (loginForm) {

    loginForm.addEventListener(
        "submit",
        async event => {

            event.preventDefault();

            clearMessage();

            const email =
                document.getElementById(
                    "email"
                ).value.trim();

            const password =
                document.getElementById(
                    "password"
                ).value;

            const button =
                document.getElementById(
                    "submit-btn"
                );

            if (!email || !password) {

                showMessage(
                    "Enter your email and password."
                );

                return;

            }

            setLoading(
                button,
                true,
                "Signing In...",
                "Sign In"
            );

            let success = false;

            try {

                await authRequest(
                    "/api/auth/login",
                    {
                        email: email,
                        password: password
                    }
                );

                success = true;

                showMessage(
                    "Login successful. Redirecting...",
                    "success"
                );

                window.location.replace("/");

            } catch (error) {

                showMessage(
                    error.message ||
                    "Unable to sign in."
                );

            } finally {

                if (!success) {

                    setLoading(
                        button,
                        false,
                        "Signing In...",
                        "Sign In"
                    );

                }

            }

        }
    );

}


// ==========================================
// SIGNUP FUNCTIONALITY
// ==========================================

const signupForm = document.getElementById(
    "signup-form"
);

if (signupForm) {

    signupForm.addEventListener(
        "submit",
        async event => {

            event.preventDefault();

            clearMessage();

            const fullName =
                document.getElementById(
                    "full-name"
                ).value.trim();

            const email =
                document.getElementById(
                    "email"
                ).value.trim();

            const password =
                document.getElementById(
                    "password"
                ).value;

            const confirmPassword =
                document.getElementById(
                    "confirm-password"
                ).value;

            const button =
                document.getElementById(
                    "submit-btn"
                );

            // Validate required fields

            if (
                !fullName ||
                !email ||
                !password ||
                !confirmPassword
            ) {

                showMessage(
                    "Please complete all fields."
                );

                return;

            }

            // Validate full name

            if (
                fullName.length < 2 ||
                fullName.length > 100
            ) {

                showMessage(
                    "Enter a valid full name."
                );

                return;

            }

            // Validate password length

            if (
                password.length < 12 ||
                password.length > 128
            ) {

                showMessage(
                    "Password must contain " +
                    "12 to 128 characters."
                );

                return;

            }

            // Confirm passwords

            if (password !== confirmPassword) {

                showMessage(
                    "Passwords do not match."
                );

                return;

            }

            setLoading(
                button,
                true,
                "Creating Account...",
                "Create Account"
            );

            let success = false;

            try {

                await authRequest(
                    "/api/auth/signup",
                    {
                        full_name: fullName,
                        email: email,
                        password: password,
                        confirm_password:
                            confirmPassword
                    }
                );

                success = true;

                signupForm.reset();

                showMessage(
                    "Account created successfully! " +
                    "Redirecting to login...",
                    "success"
                );

                setTimeout(() => {

                    window.location.replace(
                        "/login"
                    );

                }, 1200);

            } catch (error) {

                showMessage(
                    error.message ||
                    "Unable to create account."
                );

            } finally {

                if (!success) {

                    setLoading(
                        button,
                        false,
                        "Creating Account...",
                        "Create Account"
                    );

                }

            }

        }
    );

}


// ==========================================
// END OF AUTHENTICATION SYSTEM
// ==========================================