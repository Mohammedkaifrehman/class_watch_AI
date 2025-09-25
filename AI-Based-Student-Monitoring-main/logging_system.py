"""
Enhanced Logging System for AI-Based Student Monitoring
Tracks recognition attempts, performance metrics, and debugging information
"""

import os
import json
import datetime
import threading
from collections import defaultdict
import csv

# Import shared configuration
from config import BASE_DIR

class RecognitionLogger:
    """Enhanced logging system for face recognition events"""

    def __init__(self):
        self.log_dir = os.path.join(BASE_DIR, 'logs')
        os.makedirs(self.log_dir, exist_ok=True)

        self.current_session = None
        self.metrics = {
            'total_attempts': 0,
            'successful_recognitions': 0,
            'failed_recognitions': 0,
            'unknown_faces': 0,
            'quality_rejections': 0,
            'timing_issues': 0
        }

        self.lock = threading.Lock()

    def start_session(self, subject, duration):
        """Start a new logging session"""
        with self.lock:
            session_id = f"{subject}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.current_session = session_id

            # Create session log file
            session_log_path = os.path.join(self.log_dir, f"{session_id}.json")
            with open(session_log_path, 'w') as f:
                json.dump({
                    'session_id': session_id,
                    'subject': subject,
                    'start_time': datetime.datetime.now().isoformat(),
                    'duration': duration,
                    'events': []
                }, f, indent=2)

            # Create metrics CSV
            metrics_csv_path = os.path.join(self.log_dir, f"{session_id}_metrics.csv")
            with open(metrics_csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['timestamp', 'event_type', 'student_id', 'confidence', 'quality_score', 'result'])

            print(f"📝 Started logging session: {session_id}")
            return session_id

    def log_recognition_attempt(self, student_id, confidence, quality_score, face_location, success=True, error_msg=None):
        """Log a face recognition attempt"""
        if not self.current_session:
            return

        with self.lock:
            timestamp = datetime.datetime.now().isoformat()

            event = {
                'timestamp': timestamp,
                'type': 'recognition_attempt',
                'student_id': student_id,
                'confidence': confidence,
                'quality_score': quality_score,
                'face_location': face_location,
                'success': success,
                'error_message': error_msg
            }

            # Update metrics
            self.metrics['total_attempts'] += 1
            if success and student_id != 'unknown':
                self.metrics['successful_recognitions'] += 1
            elif student_id == 'unknown':
                self.metrics['unknown_faces'] += 1
            else:
                self.metrics['failed_recognitions'] += 1

            if quality_score < 0.5:
                self.metrics['quality_rejections'] += 1

            # Append to JSON log
            session_log_path = os.path.join(self.log_dir, f"{self.current_session}.json")
            try:
                with open(session_log_path, 'r+') as f:
                    data = json.load(f)
                    data['events'].append(event)
                    f.seek(0)
                    json.dump(data, f, indent=2)
            except Exception as e:
                print(f"Warning: Could not write to JSON log: {e}")

            # Append to CSV metrics
            metrics_csv_path = os.path.join(self.log_dir, f"{self.current_session}_metrics.csv")
            try:
                with open(metrics_csv_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    result = 'success' if success else 'failure'
                    writer.writerow([timestamp, 'recognition_attempt', student_id, confidence, quality_score, result])
            except Exception as e:
                print(f"Warning: Could not write to CSV metrics: {e}")

    def log_face_detection(self, faces_detected, quality_scores=None):
        """Log face detection results"""
        if not self.current_session:
            return

        with self.lock:
            timestamp = datetime.datetime.now().isoformat()

            event = {
                'timestamp': timestamp,
                'type': 'face_detection',
                'faces_detected': faces_detected,
                'quality_scores': quality_scores,
                'frame_quality': 'good' if faces_detected > 0 else 'no_faces'
            }

            # Append to JSON log with safer handling to prevent corruption
            session_log_path = os.path.join(self.log_dir, f"{self.current_session}.json")
            try:
                # Read and write with backup mechanism
                data = None
                try:
                    with open(session_log_path, 'r') as f:
                        data = json.load(f)
                except json.JSONDecodeError:
                    # Reinitialize corrupted file
                    print(f"Warning: JSON log corrupted, reinitializing")
                    data = {
                        'session_id': self.current_session,
                        'subject': 'recovered',
                        'start_time': datetime.datetime.now().isoformat(),
                        'events': []
                    }

                data['events'].append(event)

                with open(session_log_path, 'w') as f:
                    json.dump(data, f, indent=None, separators=(',', ':'))  # Compact format for speed

            except Exception as e:
                print(f"Warning: Could not write face detection log: {e}")

    def log_performance_metric(self, metric_name, value, details=None):
        """Log performance metrics"""
        if not self.current_session:
            return

        with self.lock:
            timestamp = datetime.datetime.now().isoformat()

            event = {
                'timestamp': timestamp,
                'type': 'performance_metric',
                'metric': metric_name,
                'value': value,
                'details': details
            }

            # Append to JSON log
            session_log_path = os.path.join(self.log_dir, f"{self.current_session}.json")
            try:
                with open(session_log_path, 'r+') as f:
                    data = json.load(f)
                    data['events'].append(event)
                    f.seek(0)
                    json.dump(data, f, indent=2)
            except Exception as e:
                print(f"Warning: Could not write performance metric: {e}")

    def end_session(self, final_metrics=None):
        """End the current logging session"""
        if not self.current_session:
            return

        with self.lock:
            session_log_path = os.path.join(self.log_dir, f"{self.current_session}.json")

            try:
                with open(session_log_path, 'r+') as f:
                    data = json.load(f)
                    data['end_time'] = datetime.datetime.now().isoformat()
                    data['final_metrics'] = final_metrics or self.metrics
                    data['summary'] = self._generate_summary()

                    f.seek(0)
                    json.dump(data, f, indent=2)
            except Exception as e:
                print(f"Warning: Could not finalize session log: {e}")

            print(f"📝 Ended logging session: {self.current_session}")
            self.current_session = None
            self.metrics = {k: 0 for k in self.metrics}  # Reset metrics

    def _generate_summary(self):
        """Generate a summary of the session"""
        total = self.metrics['total_attempts']
        success_rate = (self.metrics['successful_recognitions'] / total * 100) if total > 0 else 0

        return {
            'total_attempts': total,
            'success_rate': f"{success_rate:.1f}%",
            'unknown_faces': self.metrics['unknown_faces'],
            'quality_rejections': self.metrics['quality_rejections'],
            'average_quality_threshold': 'N/A',  # Could be calculated
            'recommendations': self._generate_recommendations(success_rate)
        }

    def _generate_recommendations(self, success_rate):
        """Generate recommendations based on performance"""
        recommendations = []

        if success_rate < 50:
            recommendations.append("Consider retraining the model with more diverse training data")
        if success_rate < 70:
            recommendations.append("Check lighting conditions and camera positioning")
        if self.metrics['unknown_faces'] > self.metrics['total_attempts'] * 0.3:
            recommendations.append("Many unknown faces detected - ensure all students are trained")
        if self.metrics['quality_rejections'] > self.metrics['total_attempts'] * 0.2:
            recommendations.append("Face quality issues - adjust distance and lighting")

        return recommendations

    def get_session_metrics(self, session_id=None):
        """Get metrics for a specific session or current session"""
        target_session = session_id or self.current_session
        if not target_session:
            return None

        metrics_csv_path = os.path.join(self.log_dir, f"{target_session}_metrics.csv")
        if not os.path.exists(metrics_csv_path):
            return None

        try:
            with open(metrics_csv_path, 'r') as f:
                reader = csv.DictReader(f)
                events = list(reader)

            # Calculate metrics from events
            metrics = {
                'total_events': len(events),
                'success_count': sum(1 for e in events if e['result'] == 'success'),
                'failure_count': sum(1 for e in events if e['result'] == 'failure'),
                'avg_confidence': None,
                'avg_quality': None
            }

            if events:
                confidences = [float(e['confidence']) for e in events if e['confidence']]
                qualities = [float(e['quality_score']) for e in events if e['quality_score']]

                if confidences:
                    metrics['avg_confidence'] = sum(confidences) / len(confidences)
                if qualities:
                    metrics['avg_quality'] = sum(qualities) / len(qualities)

            return metrics

        except Exception as e:
            print(f"Error reading session metrics: {e}")
            return None

# Global logger instance
recognition_logger = RecognitionLogger()

# Convenience functions for easy usage
def log_recognition_attempt(*args, **kwargs):
    """Convenience function for logging recognition attempts"""
    recognition_logger.log_recognition_attempt(*args, **kwargs)

def log_face_detection(*args, **kwargs):
    """Convenience function for logging face detection"""
    recognition_logger.log_face_detection(*args, **kwargs)

def log_performance_metric(*args, **kwargs):
    """Convenience function for logging performance metrics"""
    recognition_logger.log_performance_metric(*args, **kwargs)

def start_logging_session(*args, **kwargs):
    """Convenience function to start logging session"""
    return recognition_logger.start_session(*args, **kwargs)

def end_logging_session(*args, **kwargs):
    """Convenience function to end logging session"""
    recognition_logger.end_session(*args, **kwargs)
