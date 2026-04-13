import boto3
from datetime import datetime


ses = boto3.client('ses', region_name='ap-south-1')
s3 = boto3.client('s3', region_name='ap-south-1')
dynamodb = boto3.resource('dynamodb', region_name='ap-south-1')
BUCKET_NAME = 'daily-newspaper-editions-lingesh'       
SENDER_EMAIL = 'csbs230620@smvec.ac.in'

def get_latest_pdf_key(bucket_name):
    """Find the most recent PDF in the S3 bucket"""
    try:
        response = s3.list_objects_v2(Bucket=bucket_name, Prefix='')
        if 'Contents' not in response:
            return None
        
        # Sort by last modified date descending
        files = sorted(response['Contents'], key=lambda x: x['LastModified'], reverse=True)
        pdf_files = [f['Key'] for f in files if f['Key'].endswith('.pdf')]
        
        return pdf_files[0] if pdf_files else None
    except Exception as e:
        print(f"❌ Error listing bucket: {e}")
        return None

def send_newspaper():
    
    today = datetime.now().strftime('%Y-%m-%d')
    today_key = f'{today}.pdf'
    
    print(f"🔍 Searching for edition: {today_key}")
    
    # Check if today's edition exists, otherwise fallback to latest
    pdf_key: str = today_key
    try:
        s3.head_object(Bucket=BUCKET_NAME, Key=today_key)
        print(f"✅ Today's edition found: {today_key}")
    except:
        print(f"ℹ️ Today's edition ({today_key}) not found. Looking for latest...")
        latest_key = get_latest_pdf_key(BUCKET_NAME)
        if not latest_key:
            print("❌ No PDF files found in bucket. Aborting.")
            return
        pdf_key = latest_key

    try:
        pdf_url = s3.generate_presigned_url(
            'get_object',
            Params={'Bucket': BUCKET_NAME, 'Key': pdf_key},
            ExpiresIn=3600
        )
        print(f"✅ Using PDF for email: {pdf_key}")
    except Exception as e:
        print(f"❌ Error generating URL for {pdf_key}: {e}")
        return

   
    table = dynamodb.Table('newspaper_subscribers')
    response = table.scan(
        FilterExpression=boto3.dynamodb.conditions.Attr('active').eq('true')
    )
    subscribers = response['Items']
    print(f"✅ Found {len(subscribers)} subscribers")

        
    for subscriber in subscribers:
        email = subscriber['email']
        name = subscriber.get('name', 'Reader')
        try:
            ses.send_email(
                Source=SENDER_EMAIL,
                Destination={'ToAddresses': [email]},
                Message={
                    'Subject': {
                        'Data': f'📰 Your Daily Newspaper - {today}'
                    },
                    'Body': {
                        'Html': {
                            'Data': f'''
                            <h2>Good Morning, {name}! 🌅</h2>
                            <p>Your daily newspaper for <b>{today}</b> is ready.</p>
                            <a href="{pdf_url}"
                               style="background:#ff6600; color:white;
                                      padding:12px 24px; text-decoration:none;
                                      border-radius:5px;">
                               📄 Read Today's Newspaper
                            </a>
                            <p>This link expires in 1 hour.</p>
                            '''
                        }
                    }
                }
            )
            print(f"✅ Email sent to {email}")
        except Exception as e:
            error_msg = str(e)
            if 'MessageRejected' in error_msg and 'Email address is not verified' in error_msg:
                print(f"❌ SES Sandbox Restriction: Email {email} is not verified. "
                      "In Sandbox mode, both sender and receiver must be verified in AWS SES.")
            else:
                print(f"❌ Failed to send to {email}: {e}")


if __name__ == "__main__":
    send_newspaper()