from django.urls import path
from .views import classify_verb, upload_excel


urlpatterns = [
    path('klasifikasi/', classify_verb, name='classify_verb'),
    path('upload/', upload_excel, name='upload_excel'),  # Route baru untuk upload file
]
