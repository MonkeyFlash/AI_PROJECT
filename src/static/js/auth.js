
import { auth } from "./firebase.js";

import {
    createUserWithEmailAndPassword,
    signInWithEmailAndPassword,
    signOut,
    setPersistence,
    inMemoryPersistence
} from "https://www.gstatic.com/firebasejs/13.4.0/firebase-auth.js";


// ================= KHỞI TẠO =================

const registerForm = document.getElementById("registerForm");

const loginForm = document.getElementById("loginForm");


// ================= ĐĂNG KÝ =================

if (registerForm) {

    registerForm.addEventListener("submit", async function(event) {

        event.preventDefault();

        const email = document.getElementById("email").value.trim();

        const password = document.getElementById("password").value;

        if (email === "" || password === "") {

            alert("Vui lòng nhập đầy đủ thông tin!");
            return;

        }

        if (password.length < 6) {

            alert("Mật khẩu phải có ít nhất 6 ký tự!");
            return;

        }

        try {

            await setPersistence(auth, inMemoryPersistence);

            const userCredential =
                await createUserWithEmailAndPassword(
                    auth,
                    email,
                    password
                );

            console.log("UID:", userCredential.user.uid);

            await signOut(auth);

            alert("Đăng ký thành công!");

            window.location.replace("/login");

        } catch (error) {

            showError(error);

        }

    });

}


// ================= ĐĂNG NHẬP =================

if (loginForm) {

    loginForm.addEventListener("submit", async function(event) {

        event.preventDefault();

        const email = document.getElementById("email").value.trim();

        const password = document.getElementById("password").value;

        if (email === "" || password === "") {

            alert("Vui lòng nhập đầy đủ thông tin!");
            return;

        }

        try {

            // Không lưu phiên Firebase ở frontend
            await setPersistence(auth, inMemoryPersistence);

            // Đăng nhập Firebase
            const userCredential =
                await signInWithEmailAndPassword(
                    auth,
                    email,
                    password
                );

            const user = userCredential.user;

            // Lấy ID Token
            const idToken = await user.getIdToken();


            // Gửi Token đến Flask
            const response = await fetch("/api/session/login", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    idToken: idToken
                })

            });


            // Kiểm tra Flask đã tạo Session chưa
            if (!response.ok) {

                throw new Error("Không thể tạo phiên đăng nhập!");

            }


            // Phiên đăng nhập từ giờ do Flask quản lý
            await signOut(auth);


            // Chuyển đến trang chủ
            window.location.replace("/home");

        } catch (error) {

            showError(error);

        }

    });

}


// ================= XỬ LÝ LỖI =================

function showError(error) {

    switch (error.code) {

        case "auth/email-already-in-use":

            alert("Email này đã được đăng ký!");
            break;

        case "auth/invalid-email":

            alert("Email không hợp lệ!");
            break;

        case "auth/weak-password":

            alert("Mật khẩu không đủ mạnh!");
            break;

        case "auth/invalid-credential":
        case "auth/user-not-found":
        case "auth/wrong-password":

            alert("Email hoặc mật khẩu không chính xác!");
            break;

        case "auth/too-many-requests":

            alert("Bạn đã thử quá nhiều lần!");
            break;

        case "auth/network-request-failed":

            alert("Không thể kết nối mạng!");
            break;

        default:

            alert(error.message || "Đã xảy ra lỗi!");
            console.error(error);

    }

}
