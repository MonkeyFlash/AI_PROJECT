
// Import thư viện Firebase
import { initializeApp } from "https://www.gstatic.com/firebasejs/13.4.0/firebase-app.js";

import { getAuth } from "https://www.gstatic.com/firebasejs/13.4.0/firebase-auth.js";


// Cấu hình Firebase
const firebaseConfig = {
    apiKey: "AIzaSyAhQ2QHxGsrrbZLUEg2Na9LPfAH38j5Pyg",
    authDomain: "ai-tutor-63f7d.firebaseapp.com",
    projectId: "ai-tutor-63f7d",
    storageBucket: "ai-tutor-63f7d.firebasestorage.app",
    messagingSenderId: "150515178099",
    appId: "1:150515178099:web:ef7934d8b41da08cdee806"
};


// Khởi tạo Firebase
const app = initializeApp(firebaseConfig);


// Khởi tạo Firebase Authentication
const auth = getAuth(app);


// Xuất để các file khác có thể sử dụng
export { app, auth };
