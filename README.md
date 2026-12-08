# Nhóm 10 · Chủ đề 4 · Giữ chân khách hàng viễn thông

Bộ mã dùng để làm sạch dữ liệu, huấn luyện mô hình dự báo rời bỏ và tính lại kết quả phân tích trong báo cáo DSS & BI.

| Tệp | Công dụng |
| --- | --- |
| `filecode.py` | Làm sạch dữ liệu, ghi cờ cho giá trị `TotalCharges` được điền và tạo tệp đầu vào cho notebook. |
| `Mo_hinh.ipynb` | Huấn luyện và đánh giá mô hình XGBoost, xuất xác suất dự báo khi chạy lại. |
| `tinh_lai_so_lieu.py` | Tính bảng số liệu, độ nhạy, công suất thử nghiệm và tạo biểu đồ của báo cáo. |
| `kiem_tra_ket_qua.py` | Đối chiếu dữ liệu và tính ba kịch bản đã trình bày trong bảng Power BI. |

## Dashboard Power BI

Mở [Dashboard Nhom 10 - CD4_v2.pbix](Dashboard%20Nhom%2010%20-%20CD4_v2.pbix) trong Power BI Desktop. Tệp V2 gồm trang tổng quan và trang Rủi ro và Lift. Trên trang tổng quan, có thể thay đổi ngân sách, tỷ lệ cứu được và chi phí ưu đãi mỗi khách để xem các kịch bản.

## Chạy lại báo cáo

Dùng Python 3.13 và mở dòng lệnh trong thư mục kho. Lấy hai tệp đầu vào từ bộ nộp của nhóm rồi đặt cạnh mã nguồn với đúng tên sau.

- `Telco-Customer-Churn.csv` (dữ liệu gốc trong thư mục **Data**).
- `CD4_xac-suat_xgboost_v2.csv` (xác suất đã lưu trong thư mục **TV4**, gồm `customerID` và `p_churn`).

```sh
python -m pip install -r requirements.txt
python filecode.py Telco-Customer-Churn.csv Telco_Customer_Churn_Cleaned.csv
python tinh_lai_so_lieu.py
python kiem_tra_ket_qua.py Telco_Customer_Churn_Cleaned.csv CD4_xac-suat_xgboost_v2.csv
```

Script tính số liệu ghi các bảng vào `ketqua/data.json` và các hình vào `ketqua/`. Ba mốc đối chiếu dùng chi phí 25 USD mỗi khách.

| Ngân sách (USD) | Tỷ lệ cứu giả định | Khách được chọn | Chi phí (USD) | EV ròng (USD, làm tròn) | ROI ròng |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20.000 | 25% | 800 | 20.000 | 40.897 | 2,04 |
| 30.000 | 25% | 1.200 | 30.000 | 54.219 | 1,81 |
| 30.000 | 10% | 821 | 20.525 | 4.361 | 0,21 |

## Chạy lại mô hình

Mở `Mo_hinh.ipynb` trong Jupyter hoặc VS Code và chạy các ô theo thứ tự sau khi đã tạo `Telco_Customer_Churn_Cleaned.csv`. Notebook xuất `CD4_xac-suat_xgboost_chay-lai.csv`. Để tái lập đúng EV trong báo cáo, dùng tệp xác suất đã lưu `CD4_xac-suat_xgboost_v2.csv`.
